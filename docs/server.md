# Server

## Build and run

```sh
git clone https://github.com/incoai/splash.git
cd splash
make -j4
./splash serve --model mlx-community/Qwen3.8-27B-4bit
```

`--model` names an upstream Hugging Face model: an MLX repository
([MLX targets](models.md#mlx-targets)) such as `mlx-community/Qwen3.8-27B-4bit`, an NVFP4
repository of Model Optimizer ([Model Optimizer targets](models.md#model-optimizer-targets))
or compressed-tensors ([Compressed-tensors targets](models.md#compressed-tensors-targets))
such as `nvidia/Qwen3.8-27B-NVFP4` or `unsloth/Qwen3.8-27B-NVFP4`, a fine-grained
FP8 repository ([Fine-grained FP8 targets](models.md#fine-grained-fp8-targets))
such as `Qwen/Qwen3.8-27B-FP8`, an integer repository of GPTQ, AWQ, AutoRound
or compressed-tensors ([Integer targets](models.md#integer-targets)) such as
`RedHatAI/Qwen3.8-27B-INT4` or `cyankiwi/Qwen3.8-27B-AWQ-INT4`, or a GGUF
repository and variant, `OWNER/REPO:VARIANT`, such as
`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`.
Splash identifies the model from its own metadata and pairs the DFlash2 draft
trained for it. The first serve sets up Python dependencies and downloads the
model and its draft; each start loads the weights into memory
([Weight loading](internals.md#weight-loading)), follows the model's revision
([Revisions](#revisions)) and warms up, the console counting the steps
(`Warming up · 3 of 11 steps`): the first start after an update also prepares
the GPU's programs then, which takes a couple of minutes
([Warmup and pipelines](internals.md#warmup-and-pipelines)). Splash packages, the prebuilt format of earlier
releases, are no longer loaded ([Splash packages](models.md#splash-packages)). Public
repositories need no login; private or gated ones need `HF_TOKEN` or `hf auth login`, and a gated
one its terms accepted on its Hub page. A model's files download one at a time
over Xet, Hugging Face's storage, which fetches each over many connections; a
Xet download that fails, as when Hugging Face answers 429 Too Many Requests,
starts again over HTTPS from the files it finished. Ctrl+C
stops serving, and a second Ctrl+C stops the engine at once; stop before
upgrading.

### Engine restarts and sleep

An engine that fails is restarted at once. If it fails again within 60 s of
starting, the next restart waits 5 s, and each such failure in a row after it
doubles the wait, up to 60 s (failed restarts count); 60 s of service starts
the count anew. Splash stops restarting at once after a failure every restart
would meet again: a setting the engine refuses, a Mac that cannot run Splash,
model files it cannot serve (missing, moved or corrupt), a missing engine
executable, or a start whose GPU commands another process's memory starved
(another Splash server?), which a retry would take from that process; such a
start, the first one too, says so as one the Mac's free memory refused does
(`not enough free memory to start (Metal command … failed: Insufficient
Memory): close other applications …, or pass --max-memory …`). A
restart that failed for want of memory the Mac refused is retried, at most 60 s
apart, for as long as it fails, and neither counts toward the six below nor
starts them anew. For any other cause it stops after the sixth failure in a
row, each within 60 s of starting. Once it stops, the server logs why
(`Engine stopped · …`), naming the crash trace when `SPLASH_CRASH_TRACE=1`
recorded one ([crash traces](internals.md#failures-and-crash-traces)), and
exits with status 69 (`EX_UNAVAILABLE`), where a stop exits 0, a failed start
1, refused arguments 2 and a stop before the server runs 130 or 143; a stop
that lands as the engine stops for good may still exit 69. Until then requests
get 500 `engine_failed` in the same words. What
runs the server, such as launchd with `KeepAlive`, decides whether to start it
again, and a new server counts failures from none, so give it a
`ThrottleInterval` for a cause the next start meets again; the app shows why it
stopped. While the engine restarts, the [serve record](#serve-record) says
`recovering` and generation requests get
503 `engine_recovering`, whose message names the last failure and whose
`Retry-After` the time until the next bound on the restart's start: when it
should be ready, as long after its spawn as the start before took, then up to
30 s more while it waits for memory the Mac refused ([errors](api.md#errors)).
A replacement waits for the previous engine to exit, including one whose
launch had not returned when its start timed out. If the old process
outlives both stop periods, [`/health`](api.md) reports 503 until it exits,
and the 503 `engine_recovering` and `runtime_unavailable` messages say that
recovery is blocked, without naming the last failure.
Waiting for that process to exit does not count as a failed start or use
the replacement's startup timeout.

Splash normally retries a request once if the failed engine produced no
output. When recovery finds the old process still alive past both stop
periods, it logs the delay and ends requests waiting for that retry.
Those requests, requests that already produced output and failed retries
get `runtime_unavailable`. The HTTP status is 503 if the response has
not started. An open stream reports the error as an event. A request
waiting for a retry gets 500 `engine_failed` if restarts stop or 503
`server_shutdown` if the server stops. An engine that
fails while it runs only re-runs is restarted at once, its failure counting
toward neither the six nor the quarantine below. An engine whose
loop leaves a status request unanswered for 30 seconds, while requests are
pending or during a background status refresh, is failed and restarted by the
same rules; so is one that leaves a frame unread for 30 seconds. A request the
engine had started at each of two engine failures in a row that a request may
cause (an execution failure, broken output, or a crash by a fault signal; not
a kill, nor a command short of GPU memory) is refused with 400
`request_quarantined` for an hour the Mac is awake, or until the server
restarts. So a request whose run and re-run both fail that way gets 503
`runtime_unavailable`, and the refusal once its client's next run has failed
the engine too, while one re-run beside it is not refused for that. A
restarted engine is asked for the first engine's context, with
`--max-context` as without, and serves what its plan holds of it
([Neural Engine prefill](internals.md#neural-engine-prefill)): one whose plan
holds less, as once the Mac's memory budget shrank, serves less, and the
server serves that until a later restart regains it; `/status` reports it as
`capabilities.max_context_tokens`. A request waiting for its re-run is fitted
to a context that shrank as a new one is: its output, and its thinking
budget's share of it, to the room its prompt leaves, or, where its prompt no
longer fits, 400 `context_length_exceeded`.

Ctrl+C or SIGTERM stops the server. It first drains for up to
`--shutdown-timeout` (5 s by default): it admits nothing more, answering each
new request, and each the engine has not started, with 503 `server_shutdown`
and `Retry-After`, and `/ready` with 503, while the requests the engine runs
finish with their finish reason and usage; whatever still runs at the end ends
with the in-stream `server_shutdown` error as before. A second Ctrl+C or
SIGTERM during the drain stops at once. Then it stops its engine with SIGTERM,
which gives a persistent cache's newest restore points up to 6 s to reach the
disk, kills an engine still running 15 s later and waits up to 15 s more for it
to exit; later SIGTERMs are ignored, and a second Ctrl+C stops the engine at
once. The app stops a server with one signal and kills its process group only
after 30 s: the longest drain (15 s) and the engine's own stop (15 s) fit in
it, and only an engine that outlives its kill would keep the server past them,
45 s in all.

Timeouts and keep-alives count only time the Mac is awake: a request in flight
when the Mac sleeps continues when it wakes. While requests run, Splash keeps
the Mac from sleeping automatically, as `caffeinate -i` does; the display may
still sleep, and closing the lid or choosing Sleep still sleeps the Mac.
`serve --allow-idle-sleep` lets it sleep automatically.

### Serve record

`splash serve` writes what it is at to `serve-PORT.json` in the runtime
directory ([files Splash writes](#files-splash-writes)), beside the lock it
holds, `serve-PORT.lock`, in which it names its `pid`, `model`, `port` and
`--host` as `host`. The record is one JSON object, replaced atomically,
with the server's `pid` and its `phase`:

| `phase` | The server |
|---|---|
| `starting` | Holds the port's lock and prepares the model. |
| `loading` | Loads the tokenizer, then the engine its weights. |
| `warming` | Warms the engine up; `warmup` counts `steps_done` of `steps`. |
| `ready` | Answers requests. |
| `recovering` | Answers `/status` and refuses generation while it starts a failed engine again ([engine restarts](#engine-restarts-and-sleep)): from the failure, through the wait for the failed engine's exit and the backoff, until the engine started in its place serves. Then `ready` again, with the same `pid`. |
| `failed` | Has ended: `failure` gives the `kind`, the `message` and, for a shortfall of memory or context, its `bound` and numbers. A start that failed, or, with `kind` `stopped`, a server that stopped restarting its engine. |

The desktop app follows a start by the record. What supervises a server can
read it instead of polling HTTP: a server that restarts its engine loads the
whole model again inside the same process, so its memory falls and then grows
as in a start, and `recovering` tells that load from memory that grows while
the server should be serving; `/status` says the rest (`transport.recovering`,
`transport.restarts`, `transport.error`). A restart is one phase, not
`loading` and `warming` again: those are a process that does not answer yet
and ends if the phase fails, where a recovering server answers `/status`,
waits out a backoff before it loads, and retries a restart that failed or
stops. A server that was stopped or killed leaves its last record, so check
that the `pid` runs or that the lock is held, and take a phase you do not
know, as a later release may add one, for no news of the server. The
launcher's `starting` record and the server's first `ready` fail the start
where they cannot be written; once a server is ready, a record it cannot
write is a warning in its log, and it serves on.

### Console

The server writes its console lines, its engine's and Python's tracebacks
from one thread, in the order they come, so that a log of both streams, as
`2>&1` or the app's server log, keeps that order: status and request lines go
to stdout, errors, warnings, tracebacks and the engine's lines to stderr. A
stdout that stops draining therefore holds up stderr too. Output that stops
draining, as a log pipe whose reader stalls, holds up that thread alone, never
a request, the engine or an HTTP answer. Once 1024 lines wait, each further
line is dropped; once the console writes again, a `Warning · N console lines
dropped …` line takes their place, and `/status` counts them as
`console.dropped_lines`. A GET or HEAD of a path the server serves under no
method, a client probing for an API it might speak (Claude Code and Hermes do
at each start), is answered 404 without a line; one of a path served under
another method, a DELETE or a POST of a path not served is an `Error ·
not_found` line. A failed engine's last lines, why it failed or what
it saved as it stopped, come before the lines the server prints after the
failure, its report among them, which wait up to 1 s for the engine's stderr
to end; the failure itself reaches the requests in flight and schedules the
restart at once. At exit the server waits up to 1 s for its last lines, run
with or without `python -u`.

### Shell completion

A Homebrew install links the completions into Homebrew's directories for them
under `brew --prefix`: `share/zsh/site-functions`, `etc/bash_completion.d` and
`share/fish/vendor_completions.d`, where a shell set up for Homebrew's
completions finds them. In a source checkout, source
`install/completions/splash.bash` for Bash, `install/completions/_splash` for
Zsh after `compinit`, or `install/completions/splash.fish` for fish.

Completion suggests commands, the models in `install/suggested-models.tsv`
(the list the desktop app offers too) and installed models, a GGUF's
`OWNER/REPO:VARIANT` included, without network access. It also completes local
paths for `--model-dir`, `--draft-model`, `--mmproj`, `--lora` and
`--chat-template-file`.

## Server configuration

### Server options

`splash serve --help` lists every option with examples:

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | Required | The upstream model, `OWNER/REPO`, or a GGUF's `OWNER/REPO:VARIANT`; with `--model-dir`, the name the API reports. See [upstream model loading](models.md#upstream-model-loading). |
| `--model-dir` | None | Prepare a local GGUF file or GGUF/MLX model directory without the Hub. See [local model files](models.md#local-model-files). |
| `--mmproj` | None | A local GGUF target's vision projector; requires `--model-dir`. |
| `--lora` | None | A local PEFT LoRA adapter directory for a Hub or local model. Splash applies the adapter at runtime. See [LoRA adapters](models.md#lora-adapters). |
| `--revision` | Default branch | Select an upstream target branch, tag, or commit. See [revisions](#revisions). |
| `--draft-model` | The family's released DFlash2 draft | A repository or local directory with compatible DFlash2 weights. Muse Glimmer also accepts Meta's packed INT4 assistant. See [drafts](models.md#drafts). |
| `--draft-revision` | The draft repository's default branch | A draft branch, tag or commit; a 40-hex commit pins the draft ([Revisions](#revisions)). |
| `--language-only` | Off | Skip vision loading; image and PDF input is rejected. See [vision](models.md#vision). |
| `--offline` | Off | Start the installed model without asking the Hub, as `HF_HUB_OFFLINE=1` does; a source checkout's build uses only installed packages and local wheel directories listed in `PIP_FIND_LINKS`. It ignores pip configuration files and other pip environment settings. See [revisions](#revisions). |
| `--port` | `SPLASH_PORT` or `8000` | HTTP port. |
| `--host` | `127.0.0.1` | HTTP bind address, or `unix:PATH` for a UNIX socket. See [network and authentication](#network-and-authentication). |
| `--allowed-host` | No extra names | Additional HTTP Host name, e.g. `mymac.local`; repeatable. |
| `--allowed-origin` | No other origin | Origin whose pages may call the API from a browser or webview, e.g. `tauri://localhost`; `'*'` for any; repeatable. |
| `--api-key` | `SPLASH_API_KEY` or none | Require this key, as a bearer token or `x-api-key`, on every route but the chat page, `/health` and `/ready`. |
| `--no-webui` | Off | Disable the chat page. |
| `--max-memory` | Auto | Set the ceiling on Metal allocations in place of the automatic one, e.g. `28G`, up to the GPU's recommended working set less a margin; not combined process RSS. See [memory and context](#memory-and-context). |
| `--max-context` | Auto | Set the context limit, e.g. `100K` or `1M` (K = 1024 tokens, M = 1,000,000), up to the model's limit; past the 256K native window a model with YaRN turns it on. See [memory and context](#memory-and-context). |
| `--weights` | `original` | How a model's weights load: `original`, the default, every weight as the model's files store it; `auto` its BF16 and F16 projections, routed experts and output head in the form the engine picks, which is Q8_0, the reference GGUF quantization of their values, in about half the memory and of the bytes each decode step reads (Inkling-2-Mini's release: 0.98 GiB less weights, a one-lane decode cycle 45.1 ms against 52.6 on a 16-core M5 Pro). Against 1.7.3, the default newly keeps a checkpoint's 16-bit projections as stored, which 1.7.3 loaded as Q8_0, and loads a GGUF's as 1.7.3 did; `auto` loads a checkpoint's (MLX, Model Optimizer, compressed-tensors, Inkling 2's release) and Flash-Next's hyper-connection projections as 1.7.3 did, and a GGUF's other 16-bit projections and heads, which 1.7.3 kept as stored, as Q8_0 too (Unsloth's UD-Q8_K_XL attention projections and heads, a Flash-Next GGUF's BF16 PLE projections). Routed experts whose values MXFP8 holds exactly load as MXFP8, and every quantized weight, router, gate, norm and token table as stored, under either; a model without 16-bit projections, as most quants are, loads the same weights under both. The start's `Runtime precision` line names the mode (`--activations`, below), and the two modes of such a model keep apart [persistent caches](#persistent-cache). The desktop app shows the option only for an installed model that has such weights, as its installation recorded (`quantizable_weights` in its `model.json`: whether the engine plans any of its tensors, a GGUF's or a checkpoint's, in another form under `auto`); the app gives a model installed before 1.7.4 that record as it launches, and a start gives it to the model it starts. A model whose weights take more than the Mac's memory as stored and fit it under `auto`, such as a 35B-A3B's BF16 variant on a 64 GB Mac, is told so as it installs, before any download. See [16-bit weights](models.md#16-bit-weights). |
| `--kv-format` | `int8` | All models support `int8` and `bf16`. For [4-bit KV](#kv-cache-precision), use `nvfp4` on Qwen4-35B-A3B or `q4_gs32_zpf16` on Muse Glimmer. |
| `--state-format` | `fp32` | Recurrent state storage: `fp32`, or `bf16`, half the size, which lets memory run [more requests at once](#many-requests-at-once). See [state precision](#state-precision). |
| `--cached-states` | `int8` | Cached recurrent state storage: `int8` codes, or `exact`, in `--state-format`'s precision. See [state precision](#state-precision). |
| `--ple-memory` | Auto | Qwen3.8-Flash-Next and Qwen4-35B-A3B: read the PLE n-gram table from the SSD through a host row cache of this size, e.g. `2G`; `off` loads the whole table, 28.8 GB of Flash-Next's IQ4_NL GGUF and 11.5 GB of Qwen4-35B-A3B's. Auto streams it through a cache of at most the rows of a 128K-token prompt, less where memory is short. See [PLE table streaming](#ple-table-streaming). |
| `--ple-file-cache` | `auto` | A streamed PLE table (Qwen3.8-Flash-Next, Qwen4-35B-A3B), MLX or GGUF: `on` reads its rows through the macOS file cache while macOS reports normal memory pressure, `auto` only a table with separate code, scale and bias planes on a Mac of 48 GB or more, while its file cache is also above its floor, and as `off` otherwise, so that a row read before, by this server or an earlier one, is a copy of its kept pages instead of SSD reads (three a row of an MLX checkpoint, one of a GGUF); the pages are outside `--max-memory`, macOS takes them back as other file pages, and they are dropped under memory pressure. `off` reads every row uncached. See [PLE table streaming](#ple-table-streaming). |
| `--expert-memory` | Auto | MoE targets: the memory routed experts keep, e.g. `16G`; they stream through a store of exactly this size, which neither grows nor gives memory back, and read the other experts from the SSD when a step routes them; a size that holds every expert, or `off`, loads them all. Auto loads them all where memory holds them, else gives them what the context leaves, given back down to their floor while requests need it. See [streamed experts](#streamed-experts). |
| `--expert-file-cache` | `off` | Streamed routed experts (a MoE target under `--expert-memory` auto or a size): `on` reads the experts a decode step waits for through the macOS file cache while macOS reports normal memory pressure, so that an expert read before, by this server or an earlier one, is a copy of its kept pages instead of an SSD read; read-ahead and prefill read uncached, as with `off`. The pages are outside `--max-memory`, can approach the size of the expert files, macOS takes them back as other file pages, and they are dropped under memory pressure. A read that finds no page can take longer than an uncached one. See [streamed experts](#streamed-experts). |
| `--sparse-kv-memory` | Auto | Qwen3.8-Flash-Next and Qwen4-35B-A3B: memory for the KV blocks read back from the SSD for requests whose KV is there, e.g. `1200M`; never below its floor; auto takes the memory the history staging already sets aside. See [KV on the SSD](#kv-on-the-ssd). |
| `--idle-release` | `10m` | Time without a request before the engine unwires its memory and frees the weights, its steps' scratch and the prefix cache's memory, writing the cache to the SSD cache first; the next request restores the weights and the scratch and reads back what it reuses. Without the SSD cache, or where it takes no more writes, the cache is dropped and the next turn prefills it again. `off` keeps all of it, though `POST /v1/memory/release` still frees the weights, the scratch and the cache. The state buffers a burst of requests leaves idle go back after 10 s without a request, whatever this is set to ([memory rules](internals.md#memory-rules)). See [weight loading](internals.md#weight-loading). |
| `--max-cache-disk` | `auto` | SSD quota for cached KV pages and states: `auto` follows the volume, a quarter of its free space beyond a floor of 10 GiB (5% of a volume under 200 GiB), at most 32 GiB; a size such as `16G` is held as given while the volume keeps that floor; `0` turns the cache off. Kept for the session, or across restarts with `--persistent-cache`. See [SSD cache](#ssd-cache). |
| `--max-cache-disk-writes` | `0` (no limit) | The most the SSD cache writes a day, e.g. `200G`. See [SSD cache](#ssd-cache). |
| `--cache-history-spacing` | `8K` | How far apart, in tokens, the SSD cache writes the points of a conversation's earlier turns once it goes on, from `4K`. A turn regenerated or edited there recomputes from the nearest one: a smaller spacing recomputes less and writes more to the SSD. Needs the SSD cache. |
| `--log-reuse-divergence` | Off | `on` logs, for each request whose prompt parts from the cached KV before its end, a `Reuse divergence · request N · cached C · KV K · page P · token T · cached ids … · prompt ids …` line: the tokens it resumed at, where the KV match ended, the first page no block matched, the token where the prompt parts from the cached block that shares most of that page, and up to 8 token ids of that block and of the prompt from there. Ids only, never text; `cached ids none` where no page matched before it. |
| `--persistent-cache` | Off | Keep the SSD cache across restarts. See [persistent cache](#persistent-cache). |
| `--cache-dir` | `~/Library/Caches/Splash/prefix-cache` | Where `--persistent-cache` keeps its files; needs `--persistent-cache`. |
| `--served-model-name` | None | Additional model name the API accepts; repeatable. See [API model aliases](#api-model-aliases). |
| `--announce-served-name` | Off | Report the first `--served-model-name` in responses; needs `--served-model-name`. |
| `--sampling-default` | None (the served family's published `temperature`, `top_p` and `top_k`; the neutral value for the rest) | Value of a sampling field that a request leaves out; repeatable, e.g. `temperature=0.6`. See [sampling](api.md#sampling). |
| `--reasoning-effort` | `SPLASH_REASONING_EFFORT` or each request's own | Effort of every Chat, Responses and Messages request, whatever the request asks; `none` (or `off`) turns thinking off. See [default reasoning effort](#default-reasoning-effort). |
| `--default-reasoning-effort` | `SPLASH_DEFAULT_REASONING_EFFORT` or the template's | Effort of Chat and Responses requests that set none. See [default reasoning effort](#default-reasoning-effort). The desktop app's Thinking menu offers the efforts the installed model's own chat template tells apart, with its default named, as its installation recorded them (`reasoning` in its `model.json`, what `/v1/models` reports). |
| `--thinking-token-budget` | `SPLASH_THINKING_TOKEN_BUDGET` or none | Thinking tokens of a request that sets no budget. See [thinking token budget](#thinking-token-budget). |
| `--thinking-end-text` | `SPLASH_THINKING_END_TEXT` or the template's close | Text that ends thinking where a budget runs out, `</think>` its last token, which stands for Inkling 2's `<|end_message|>` and Muse Glimmer's `<|eom|>`; unset, the close the chat template writes after a reasoning. See [thinking token budget](#thinking-token-budget). |
| `--strict-thinking` | `SPLASH_STRICT_THINKING` or off | While a request's thinking is open, never end its output on a stop token: `auto`, only a request that offers tools, as an agent's turn does; `on` (the flag alone), every one; `off`, none. See [strict thinking](#strict-thinking). |
| `--chat-template-file` | The model's own | A Jinja chat template to render every request with, in place of the model's. See [custom chat templates](models.md#custom-chat-templates). |
| `--max-request-size` | `128M` | Largest HTTP request body. See [request limits](api.md#request-limits-and-timeouts). |
| `--max-image-pixels` | `4194304` | Maximum resized pixels per image. An image's vision scratch grows with its patches (pixels / 256), to about 600 MiB at the default for Qwen's tower and about 500 MiB for Inkling 2's. For Inkling 2, which pads an image rather than resize it, pixels / 256 is the most 20-pixel patches an image keeps its size within: 16,384 at the default, which is 4,096 tokens or about 6.5 megapixels; for Muse Glimmer, pixels / 1,024 is the most 28-pixel tokens it resizes an image into, 4,096 at the default, and pixels / 4,096, at most 256, is the most 56-pixel tokens it resizes a video's frame into ([Vision](models.md#vision)). |
| `--request-timeout` | None | Time a request may take from its arrival; a request's own `timeout` can only shorten it. |
| `--shutdown-timeout` | `5` | On a stop, the time requests the engine runs get to finish while new and waiting ones get 503 `server_shutdown`: seconds, at most 15; 0 or `off` ends them at once. Five seconds give a stream 400 to 500 more tokens at four busy lanes (80 to 100 tokens a second each on Qwen3.6-35B-A3B, 48 GB M5 Pro), about 1,000 alone, and keep a model switch in the app short. |
| `--queue-size` | `auto` | Requests admitted at once, running or waiting; more get 503 with `Retry-After`. `auto` admits twice `--max-concurrent-requests` and at least 32 (32 up to 16 lanes, 128 at 64); a size set below `--max-concurrent-requests` is raised to it, with a warning at the start. |
| `--max-concurrent-requests` | `4` | Requests the engine runs at once, 1 to 64: its lanes, each holding a request from its start to its end, and a decode step holds up to 16 rows of each, at most 512 (64 rows at four, 128 at eight, 512 from 32 lanes on): a verify block a lane up to 32 lanes, past them the 512 rows shared, a draft's block a lane at 64. More let more clients be answered together, each slower, and take memory for their states and arenas: a start holds each lane's share of the decode arena whether it runs a request or not (about 20 MB a lane on Qwen3.6-35B-A3B: its logits, masks and tables), and a request its lane's state while it runs; the app offers 32 and 64 lanes only past 36 GB, and takes them typed in on a smaller Mac. Where that streams more of the weights than four lanes would, the start logs both stores; else where it leaves less context than four would serve, with the same SSD cache staging and Neural Engine split and no more than `--max-context`, the start logs both contexts and `/status` reports four's as `memory_plan.budget.default_lanes_context_tokens` (0 otherwise). Where the planned memory holds fewer lanes' states beside one request of the context served, as at a tight `--max-memory` on a model whose lane state is large (200 MiB on Qwen3.6-35B-A3B), requests beyond those wait for a lane's memory although lanes are free: the start says how many run at once and what would hold one more (a larger `--max-memory`, a smaller `--expert-memory` where the routed experts stream, or a smaller `--max-context`), and `/status` reports it as `memory_plan.budget.concurrent_requests`. Requests mostly hold far less than the context served, and admission prices each by its own tokens, so where memory runs fewer requests than the lanes, the start also says how many run at once at 4K, 16K and 32K tokens of context each, those up to the context served, each with its own KV, and `/status` reports them as `memory_plan.budget.typical_requests`; it names too what leaves states and KV more of the memory at any context, with what each saves: `--state-format bf16` where the recurrent state is FP32, and `--language-only` where the vision tower loaded. See [many requests at once](#many-requests-at-once). A step of more rows runs other kernels than one of fewer, which add the same products in another order, so a request's scores can move in their last bits with the requests that share its steps. Its projections keep bf16 activations at any rows but a rotated PQ2_0 model's (Ternary-Bonsai), which decode in int8 from 16 rows on; its attention scores INT8 queries (`--activations`, below) in a step where any of the requests has a history long enough for them ([sampling](api.md#sampling)). |
| `--decode-share` | `0.5` | Decode time owed per unit of prefill time while other requests generate. Under a backlog of prompts and streams, decode gets about SHARE / (1 + SHARE) of the GPU's time, a third at the default, and more where one decode cycle takes longer than the time a unit owes it, as with many requests: up to about half, as `--decode-gap` bounds a cycle beside a waiting prompt. Under closed-loop load, where clients send their next request once the last is answered, that is no cap on throughput, which follows from the requests answered and their prompts' rows. A request waiting for memory on its way back is owed decode time too, and the prompt's next unit waits for that memory until its last unit has ended for as long as it took, at most `--decode-gap`. Higher keeps their output faster during a long prompt and slows that prompt; `0` alternates one command each. It also counts in how long later arrivals may keep a prompt waiting (`--decode-gap`). |
| `--decode-gap` | `500` | G, in milliseconds: the longest a prompt's prefill unit (a command, or one pass of one) runs while requests of its priority or a higher one generate, as its commands' measured cost puts it. Their wait between two token events stays within about G and one decode cycle, longer only where one layer of a pass, a unit at its fewest rows (512, or the Neural Engine split's least rows where more), a prompt's last rows within a tenth past G or such a unit's time, or with the split a unit that takes with it the rest it would leave below those rows take longer, or for the other causes `/status` counts in `metrics.decode_gap_causes`. That cycle keeps within G too, by the cost the start measured for its step, while a prompt of its requests' priority waits to prefill: under `--verify-rows auto` it takes the step of the most expected tokens per cost among those within G, or a row a request where none past that is, where an unbounded cycle of a draft's block a request, 512 rows at 64 requests, could take about a second. Cycles that verify every row (`--verify-rows all`), those at a lane count the start priced no step for, and those of a model whose experts stream, which their cost line sizes, take no bound. Lower keeps their output smoother and slows that prompt, whose units pay their commands' fixed part, or its passes their turnaround, more often; their cycles beside it verify fewer rows, so they take fewer tokens a cycle. It shortens units down to those 512 rows and passes down to one layer: where they already take longer than G, as a 27B's 512 rows do at 250 ms, lower changes only the cycle's bound, and higher lengthens units as before. It takes whole milliseconds from 1 to 30,000, the 30 s past which the server takes a silent engine for hung (`loop.stall_budget_ms`), as a client would a stream held silent as long. It also sets the least time later arrivals' prefill, and the decode before each of its commands, may keep a prompt waiting before that prompt leads, a long one only within 35% of prefill time, which all long prompts share, the oldest first: `--max-concurrent-requests` less one times G and the `--decode-share` of it, seven times at most, 2.25 s at the defaults. A prompt whose own prefill takes longer than one such unit and its decode, 0.75 s at the defaults, waits as many times that prefill instead, up to two minutes. `/status` reports it as `scheduler.decode_gap_target_ms`. See [prefill and decode scheduling](internals.md#prefill-and-decode-scheduling), and for the cycles' bound [kernels](internals.md#kernels). |
| `--gpu-share` | `100` | The target share of GPU time, a whole percent from 50 to 100. Below 100 each prefill or decode command owes a pause of its duration times `(100 / PERCENT − 1)`. Once the commands owe 50 ms, the engine holds admission and planning back for all they owe. A command's time runs from its plan to its end, including waits for the server's masks or the SSD cache's reads. A draft-ahead tail can still run as a pause begins. On a 48 GB M5 Pro MacBook Pro (High Power mode) decoding Qwen4-35B-A3B UD-Q4_K_M for one client, 75 decoded at 73-75% of the speed at 100 with the GPU at 18 W instead of 24-25 W and the fans at about 5,000-5,300 rpm after 3-5 minutes instead of about 7,500, and 50 at 48-50% with 12 W and the fans at their floor, about 2,400 rpm, for the first 3 minutes and at about 4,100-4,300 after 7-11 minutes; an M5 Max Mac Studio, whose GPU runs a command a little slower after a pause, decoded at 70-73% and 44-48%, its GPU at 21-23 and 12-14 W instead of 30-32 W and 2-9 and 7-15 °C cooler, its fans at their floor at every share. It refuses less than 50: a command would wait longer than it ran, nine times as long at 10, a request cancelled while its prompt shares a command in passes with others would end only after their passes and the pauses between them, and a GPU that idles that long runs each command up to 40% slower (10 decoded at 7-8% of the speed), while 50 already halves the GPU's power. `POST /v1/gpu-share` changes it while the server runs, and `/status` reports it and the time the engine waited (`gpu_share`). See [GPU share](internals.md#gpu-share). |
| `--disable-ane` | Off | Prefill on the GPU alone. By default, a dense model can also use the Neural Engine for long prompts when that is faster. A [LoRA adapter](models.md#lora-adapters) that changes any dense FFN projection keeps prefill on the GPU. See [Neural Engine prefill](internals.md#neural-engine-prefill). |
| `--recalibrate-ane` | Off | Calibrate the Neural Engine's share of long prompts again at this start instead of taking the one this Mac kept, as after a start beside another client of the Neural Engine; needs the Neural Engine, which `--disable-ane` turns off. See [Neural Engine prefill](internals.md#neural-engine-prefill). |
| `--activations` | `auto`; Inkling-2, Qwen4-35B-A3B and Muse Glimmer: `bf16` | On M5 and later Macs, whose GPUs multiply int8 at twice their bf16 rate, `auto` rounds activations to int8 on the paths chosen for their speed and leaves the others bf16: prefill chunks of more than 64 rows through a target's MLX 4-, 5- and 8-bit weights in groups of 64 and its Q8_0 weights (a GGUF's attention and GDN projections), a resident MoE model's MLX 4- and 5-bit experts in groups of 64 too, in chunks of six or more routes an expert (192 rows on Qwen3.6-35B-A3B), rounded per row and 64 inputs, about a quarter less time to the first token on Qwen3.8-27B MLX 4-bit; a Ternary-Bonsai (rotated PQ2_0) model's decode, its vocabulary heads included, in every projection plan of 16 rows or more whatever its lanes, 13-16% less time a cycle on a 20-core M5 Pro; and attention over the INT8 KV cache where a split reads 8 pages or more, 4-7% sooner first tokens at 32K-64K (see [KV cache precision](#kv-cache-precision)). An image encode keeps every activation bf16 under either value, an Inkling 2 Q8_0 projector's too ([Vision](models.md#vision)). `bf16` is a precision opt-out for evaluations and bf16 parity: every activation stays bf16, and a [persistent cache](#persistent-cache) keeps what it computes apart from what an `auto` run computed, so neither restores the other's. What `auto` costs, as next-token KL against bf16: about 2.2e-3 for Qwen3.8-27B MLX 4-bit's prefill on the GPU alone, 2.8e-4 for Bonsai's decode, and with INT8 queries 1.37x the KL the INT8 KV cache alone gives Qwen3.8-27B. The Neural Engine split, which multiplies its part in int8 whatever this option, has its own switch, `--disable-ane`. Each start prints one line once its warmup has planned every class of chunk and step, `Runtime precision on GPU family N with C cores: …`, that names how the target's 16-bit projections loaded (`--weights`: `q8, 16-bit projections as Q8_0` or `published, as their files store them`), the KV format, the cached states' storage and the activations it runs at: under `auto`, the int8 paths this model's plans took on that GPU (prefill chunks of more than 64 rows, rotated PQ2_0 projections in decode and in prefill chunks of up to 32 rows) and whether its attention scores INT8 queries over long histories, none of them on a Mac before M5; and whether a Neural Engine split serves, which multiplies its share in int8; `/status` reports `--cached-states` and `--activations` as `identity.cache.cached_states` and `activations`, beside the KV format. See [kernel selection](internals.md#kernel-selection). Inkling-2's default is `bf16`, since `auto` takes only about 3 to 8% off its prompts, and Qwen4-35B-A3B's, since its GGUFs' int8 paths take nothing off its prompts (4K and 32K prefill within 2%) while moving its next tokens most of any precision option (median KL 7.7e-3 against bf16); `--activations auto` gives either `auto`, which takes about a tenth off a 4K prompt's GPU time on Qwen4-35B-A3B's MLX 4-bit checkpoint (32-core M5 Max): less than the 13-19% it took off the time to the first token in 1.8.2 (7.7K-41K tokens, 20-core M5 Pro), as bf16 experts prefill faster since. Muse Glimmer's default is `bf16` as well. `auto` prefills it faster where its projections take an int8 path: an MLX 4-bit pack's in groups of 64, which take the int8 prefill tile, and a GGUF's Q8_0 ones, as ggml-org's Q4_K_M's attention's are and every one of its BF16 release's under `--weights auto`; its publisher's Q4_K GGUF's take none, so that there only its attention's INT8 queries over long histories change. Where `auto` changes its arithmetic, on those paths and queries, it is less exact: its next tokens move further from the fp32 reference's than on bf16, and beside a [LoRA adapter](models.md#lora-adapters) on its attention its rounding can take much of the update away at a row. `--activations auto` gives it `auto`. |
| `--loop-adapter` | none | A looped Qwen4 adapter's folder, `loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors` as [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) ships them (its `mlx/default_t2` or `mlx/default_t3`), local or as `OWNER/REPO:FOLDER`, fetched at start: the target runs the loop the manifest names, its middle layers two or three times a token. Qwen4-35B-A3B alone; see [loop adapters](models.md#loop-adapters). |
| `--verify-rows` | `auto` | The rows decode cycles verify: `auto` gives each cycle the step of the most expected accepted tokens per cost, by the costs the Mac measured at a start and what its cycles show a long history adds to them (on a target whose experts stream, the rows whose chance of a token is worth their time by its cycles' cost line, within a step of the expert store's fewest whole rounds of 32 rows that hold an anchor a lane and a draft's block: one round up to 24 lanes, two up to 56, three past them), which is faster but makes greedy and seeded outputs vary from run to run; `all` verifies every row of a draft's block a lane, whatever output it has left, so those outputs repeat when a request runs alone with the same cached prefixes and memory to spare, though a repeat the prefix cache serves can differ from its first run (to compare cold runs, give each request a fresh `cache_salt`); on a target whose experts stream, its steps of five lanes or more pass the expert store's 32 rows and load their experts in two rounds or more, as many as their rows may route experts. See [drafts](models.md#drafts) and [sampling](api.md#sampling). |
| `--mtp-depth` | `4` | The tokens each chain of a Gemma 4 checkpoint's MTP drafter (`language_model.mtp.*`) drafts, 1 to 15, which a cycle of a model served without a draft verifies where no lookup chain matches; `off` (or `0`) loads no drafter. Each request the drafter drafted for ends with an `MTP · request N · …` line, and a stop with an `MTP summary · requests N · …` line: chains drafted and verified, the drafts accepted by depth, and the cycles it drafted none and why (a lookup chain matched, the step laid the chain no row, …). Its chains run in each cycle's command ahead of the target's part, so their time is the cycle's, and their tokens count in the request's speculative counts. Other models ignore it. |
| `--mtp-precision` | `4bit` | How the MTP drafter's projections load: `4bit` quantizes them as MLX's affine 4-bit in groups of 64, `bf16` keeps them as the checkpoint stores them, about four times the memory and the bytes a draft reads. |
| `--mtp-keep-list` | none | A file of the tokens the MTP drafter may draft: UTF-8 text whose first line is `# splash-keep-list v1 vocab=N`, `N` the model's vocabulary, then one decimal token id a line, strictly ascending, at least one. The drafter loads a copy of its head's (its `embed_tokens`, 262,144 rows on Gemma 4 26B-A4B) rows of those tokens beside the whole head, and a lane's chain drafts over the copy, reading that share of the head's bytes, while its token and its last 63 tokens lie in the list, else over the whole head, as a DFlash2 draft chooses its vocabulary subset ([Gemma 4's checkpoints](models.md#gemma-4s-checkpoints)); the `MTP` lines count the chains over each (`narrow head`, `full`). The copy costs its rows' bytes (41 MiB for 75,030 tokens at 4-bit). The drafter's input still embeds any token, and the target verifies every draft, so answers do not change. The start refuses a file of another header or vocabulary, an id past the vocabulary, out of order or not a number, naming the line, and an empty list. |
| `--output-keep-list` | none | **Lossy**: answers can differ from the full model's, as a token off the list is never written. A file, as `--mtp-keep-list`'s, of the tokens a Gemma 4 MLX checkpoint may write. Its output head (the token table, 262,144 rows on Gemma 4 26B-A4B, which every row of a decode cycle reads) loads those rows alone, the last repeated to a whole 512 rows, and a DFlash2 draft (`--draft-model`) proposes from the same rows, its candidates the listed tokens; a token off the list has no logit, so it is never selected or sampled, a grammar's or token mask's tokens are those it shares with the list (a request whose mask admits none of the list fails, as one whose logits admit no token), a drafted or looked-up token off the list is rejected by its verification, and a score request that names a token off the list fails (`score logit is not finite`). Selected tokens are vocabulary ids, and a prompt may hold any token. The engine refuses a malformed file as `--mtp-keep-list` does, a list without a stop token (`<eos>`, `<turn\|>`, `<\|tool_response>`), and any other model; the server, before the engine starts, a list without a token its chat format reads a reply's reasoning and tool calls by (`<\|tool_call>`, `<tool_call\|>`, `<\|"\|>`, `<\|channel>`, `<channel\|>`, `thought` and the newline after it; `constraints.check_output_keep_list` reads them from `server/chat_format.py`). On an M3 Pro the head of 181,760 rows took 2.65 ms a row against 3.82 for all (`gguf-projection-benchmark af4g64 2816 K logits`). |
| `--experts-per-token` | the model's (8) | Routed experts a Gemma 4 token takes in prefill and decode, 1 to 16 and at most the model's experts (128); the MTP drafter, a dense FFN, is untouched. The router ranks all experts by score and weights the chosen ones as `--expert-weight-scale` says; buffers, tiles and the expert store's plan take the served count. Another count than the model's keeps a persistent cache and step costs of its own. A research option: answers change. |
| `--expert-weight-scale` | `raw` | `raw`: the chosen experts' weights are the softmax of their scores, as the model weights its own 8 (Gemma 4 renormalizes over the chosen, so they sum to 1 at any count). `mass`: the MoE output after its norm (`post_ffw_norm_2`, which takes back any common factor of the weights) is times the chosen experts' share of the softmax mass of the model's own top 8, the sum of the top N's over the top 8's softmax weights (arXiv 2612.13386 Eq. 4, token alpha). The same as `raw` at the model's own count. |
| `--ane-dense-ffn` | Off | `ROWS`, 128 to 2048: a Gemma 4 target's dense FFN (GELU, beside its experts) runs whole on the Neural Engine in prefill chunks of `ROWS` rows or more, W8A8 from its weights at the start, while the GPU runs the experts; the start verifies it against the GPU's (`Neural Engine FFN split at the given share 1.00 ...`). No calibration or breaker: a research option, to be measured. Any other model is refused. |
| `--ane-dense-ffn-precision` | `w8a8` | The values `--ane-dense-ffn`'s Neural Engine FFN reads. `w8a8`: int8 weights and activations, each row and token under its own scale. `fp16`: the same rotated, scaled weights, inputs and intermediate rows in fp16, unrounded to int8: closer to the GPU's FFN, twice the weight staging memory. Needs `--ane-dense-ffn`. |
| `--cpu-prefill` | `auto` | `off`, `on` (0.15) or a share up to 0.5: the performance cores compute that share of a Gemma 4 target's attention input projections (q, k, v) in FP16, beside the GPU, in prefill chunks of 1,024 rows or more. `auto` is `on` for the 26B-A4B on an 18-core M3 Pro, where it reads agent histories in 1.7% less time, and `off` on every other GPU, unmeasured. Holds FP16 copies of that share of the weights (about 250 MB at 0.15), which the memory plan counts. Past its best share the GPU waits for the CPU. A product that fails is computed again and stops the split, as eight in a row of over 500 ms do. A share given for any other model is refused. |
| `--ane-attention` | `off` | `on`: in the full-attention layers of a Gemma 4 26B-A4B target over INT8 K/V, the Neural Engine attends the oldest whole pieces of 4,096 history tokens (at most four) in FP16 while the GPU attends the rest, in prefill commands of one prompt's 1,024 rows or more. The pieces follow both agents' measured rates, none where that gains less than 5%. `auto` is `on` on Apple9 GPUs and `off` elsewhere. Holds about 240 MB of surfaces, which the memory plan counts. A failed evaluation runs its command again on the GPU and stops the split; a start whose check fails serves on the GPU alone. Answers can differ slightly ([Attention shared with the Neural Engine](internals.md#attention-shared-with-the-neural-engine)). `on` for any other model is refused. |
| `--organ` | none | **Lossy**: a [CORTEX organ](organs.md) file (`organ.safetensors`) a Gemma 4 MLX checkpoint's final hidden rows pass before the head; rows it does not fire in are unchanged. Repeatable, at most 8 with `--organ-observe`. `/status` counts its fires (`organs`). Experimental. |
| `--organ-observe` | none | An organ file that only counts where it would fire (`/status` `organs`) and changes no answer. Repeatable. |
| `--allow-idle-sleep` | Off | Let the Mac sleep automatically while requests run; by default it stays awake until they finish (the display may still sleep). |

Sizes (`--max-memory`, `--max-cache-disk`, `--max-cache-disk-writes`,
`--max-request-size`, `--ple-memory`, `--expert-memory`, `--sparse-kv-memory`) are a whole number of bytes, or one with a `K`, `M` or
`G` suffix in binary units: `28G` is 28 GiB, and `28GB`, `28GiB` and `28g` say
the same. With a suffix the number may have a fraction, rounded down to whole
bytes: `2.5G` is 2,560 MiB. Token counts (`--max-context`) are a whole number, or one with a `K`
suffix of 1024 tokens or an `M` suffix of a million: `100K` is 102,400 tokens and `1M` is
1,000,000. `--max-memory`, `--max-context`, `--max-cache-disk`,
`--ple-memory`, `--expert-memory` and `--sparse-kv-memory` also take `auto`, their default,
`--ple-memory off` and `--expert-memory off` load the whole table and every expert, `--max-cache-disk 0` turns the SSD cache off,
and `--max-cache-disk-writes 0`, its default, sets no write budget. Durations
(`--idle-release`, `--request-timeout`) are seconds, or a number with an `s`,
`m` or `h` suffix, such as `90s`, `30m` or `1.5h`; `--idle-release off` turns
the timer off, and only `POST /v1/memory/release` then frees the weights, the
steps' scratch and the cache.

### Many requests at once

With a larger `--max-concurrent-requests` more clients get their first token
soon and the total of tokens a second grows, while each stream runs slower. How
far the total grows depends on the model. Decoding alone after 2K tokens of
context on a 16-core M5 Pro, Qwen3.6-35B-A3B in MLX 4-bit goes from about 465
tokens a second at 4 requests to 1,000 at 24, and Qwen3.8-27B in MLX 4-bit from
about 245 to 310 at 16 and no further: past that point a dense model's extra
requests only shorten the wait for a first token.

Each running request holds a state beside its KV: 161 MiB on Qwen4-35B-A3B, 200
on Qwen3.6-35B-A3B and 394 on Qwen3.8-27B. Muse Glimmer keeps no recurrent
state, so a request's is its draft's alone, 47 MiB, which `--state-format`
does not change (below). With many short requests these
states, not the KV, often fill the memory, which then runs fewer requests than
`--max-concurrent-requests` allows while the others wait for one to end. The
start then says how many it runs at 4K, 16K and 32K tokens of context each.

For 32 requests or more on a Mac whose memory limits them, add
`--state-format bf16`. It halves the recurrent part of that state, which leaves
101 MiB a request on Qwen4-35B-A3B, 140 on Qwen3.6-35B-A3B and 250 on
Qwen3.8-27B:

```sh
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --max-concurrent-requests 64 --state-format bf16
```

On a 48 GB M5 Pro, with 64 clients sending short prompts to a 4-bit
Qwen4-35B-A3B at `--max-concurrent-requests 64`, it brought the median first
token from about 1.0 s to 0.6, and the 99th percentile after the first wave from
2 to 3 s to 0.9, at the same tokens a second. What it costs is precision: the
state is rounded to BF16 each time it is stored
([state precision](#state-precision)).

Muse Glimmer's requests hold little beside their KV: a lane state of 47 MiB,
and INT8 KV of 6.9 KB a token past a floor of 85 MB a lane, its sliding
layers' window ([memory and context](#memory-and-context)). Where their
growing KV outruns the memory, a request is suspended and goes on once others
end.

### Network and authentication

The default listener is `127.0.0.1:8000`. To accept LAN connections:

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --host 0.0.0.0 --api-key YOUR_KEY
```

Connect to the server's LAN IP. Without an API key any device that reaches the
server can use it; the server warns at startup without one. `--host` selects the
IPv4 bind address;
`--allowed-host NAME` accepts an additional HTTP Host name, such as the Mac's
`.local` name, a custom DNS name or a proxy hostname. It does not change the
listener or allowlist client IPs. A request that names the server any other way
gets 403 with the `--allowed-host` flag that would accept it; the check keeps out
web pages that rebind a DNS name to this address. The chat page works over plain
HTTP from another machine too, and behind a proxy that serves it under a path,
such as `https://example.com/splash/`, and strips the path from what it
forwards: the page names its files and the API relative to its own address, so
it is opened at the path with its trailing slash.

From a phone on the same network, open the chat page at the server's LAN IP,
such as `http://192.168.1.50:8000/`, since some Android networks do not resolve
the Mac's `.local` name; the page asks for the API key. Plain HTTP leaves the
key and the prompts readable on the network, so use it only on a network you
trust. The Mac may sleep between requests, and then answers nothing
([engine restarts and sleep](#engine-restarts-and-sleep)). From elsewhere, reach
the server over a private network such as Tailscale, with an API key and
`--allowed-host` for its name there, or through the HTTPS proxy above, not a
port forwarded from the internet.

`--host unix:PATH` listens on a UNIX socket at `PATH` instead of a TCP port, so
that the server listens on no IP address and file permissions decide who
connects: a client needs write permission on the socket, which is created
under the server's umask, and search permission on its directory. `PATH` is
at most 103 bytes long, the longest socket path macOS takes; a relative one is
taken from the directory the server starts in, and may fit where the whole
path does not. One server serves a path: it holds a lock, `PATH.lock` beside
the socket, from before it binds until it has removed the socket as it stops.
A second server at the path is therefore refused, also while the first still
loads its model. The lock file itself stays, unlocked, after a stop and after
a start that was refused: one removed could still be held by a server beside
a new file of its name. With the lock held, no Splash server is behind a
socket already at the path, and a start replaces one that refuses its
connection, as the socket a killed server left behind does, and one its
sandbox does not let it connect to. A socket that accepts a connection stays,
as do one whose permissions refuse the server's user and a file of another
kind, and the start is refused. So is a start that finds a symbolic link at
`PATH` or at `PATH.lock`: the server follows neither. A link put at `PATH`
while the server starts is followed by the bind, and the start is then
refused: keep the socket in a directory only you write to. A sandbox's profile must
let the server bind `PATH` and accept there, and write `PATH`, which it
creates and removes, and `PATH.lock`; it may refuse the server a connection
to `PATH`.
`--port` names the server's lock and [record](#serve-record),
`serve-PORT.lock` and `serve-PORT.json` in the runtime directory, as it does
for every `--host`, so two socket servers take two ports though neither
listens on one; `/status` reports `instance.host` as `unix:PATH` and
`instance.port` as null. Clients connect with, e.g.,
`curl --unix-socket PATH http://localhost/health`, and the Host check applies
as it does over TCP: a request names the server `localhost`, a loopback
address or an `--allowed-host` name. The agent commands reach a server at
`127.0.0.1:PORT` alone and find none where it listens on a socket, which their
refusal names ([agent launchers](#agent-launchers)): forward a loopback TCP
port to the socket and give them that port, whose `Host: 127.0.0.1:PORT` the
relay passes on and the check accepts. The desktop app serves on TCP alone.

Set `SPLASH_API_KEY` in the server and agent shells to require authentication;
`serve --api-key KEY` overrides the server's environment value. Every request
then needs `Authorization: Bearer KEY` or `x-api-key: KEY` (one that sends both
needs the key in both), `/status` and `/metrics` included; only the chat page,
`/health`, `/ready` and browsers' `OPTIONS` preflights stay public. The chat
page asks for the key once the server answers 401 and does not persist it. Use
`serve --no-webui` to disable the page. Authentication is off by default, and
the server then ignores any key a client sends, so a client that insists on
one can send any value.

A page served elsewhere, or an application's webview such as Jan's and other
Tauri apps', calls the API from another origin, which its browser names in
`Origin`. `--allowed-origin ORIGIN` admits one, such as `tauri://localhost` or
`http://localhost:3000`; repeat it for more, or pass `'*'` for every origin. The
server then answers the browser's preflight `OPTIONS` request and names the
origin in `Access-Control-Allow-Origin` on its responses, which let the page
read `Retry-After` and `WWW-Authenticate` too. A page of any other origin gets
403. Its browser hides that response from the page, which sees a network error,
so the server prints the refused origin and the `--allowed-origin` flag that
would accept it, once per origin. A `file://` page or a sandboxed frame sends
`Origin: null` instead, which only `'*'` admits; the server does not print its
refusal. Origins match exactly: a pattern such as `tauri://*` or
`http://*.example.com` is refused at startup; only a bare `'*'` admits every
origin. With `'*'` every page open in a browser that reaches the server can use
it, so set `--api-key` too; the server warns at startup without one.

Use `--port 8001` or set `SPLASH_PORT=8001` to select another port. The agent
launchers take the same `--port`, as in `splash pi --port 8001`, or read the
same `SPLASH_PORT`; `--port` overrides it. They pass every other argument,
`--help` included, to the agent; to pass an agent's own `--port`, start its
arguments with `--`, as in `splash opencode --port 8001 -- --port 4096`.
Separate ports allow separate servers. Each plans its memory from the whole Mac,
as if it ran alone, so give each a `--max-memory` that leaves room for the
others. The packaged agent launchers connect to loopback, so use a listener
that includes loopback when launching agents locally.

### Memory and context

Splash sizes memory and context when it starts. Its Metal budget is the GPU's
recommended working set less a small margin, and at most nine tenths of the
Mac's memory: at their default wired limit, the 16 to 128 GB Macs measured
leave 32 to 12% unwired, more than that tenth; larger Macs were not measured.
`--max-memory` sets the budget in place of that, such as `--max-memory 28G`, up
to the recommendation less its margin, and the log says when a larger one is
capped. On a Mac whose GPU wired limit was raised (`iogpu.wired_limit_mb`), the
recommendation follows the raised limit: the automatic budget still leaves a
tenth of the memory unwired, and only an explicit `--max-memory` goes past
that, up to the recommendation. The
automatic plan takes the whole budget, its streamed stores starting with no more
than the host's memory leaves the engine when it starts (below); on a Mac that
also runs other applications, `--max-memory` leaves them room whatever they hold
later: the automatic expert store and PLE row cache are planned smaller with it.
The budget caps Metal allocations, not combined process RSS. The context limit
is the model's native window, 256K tokens for the Qwen families and Flint,
1,048,576 for Qwen4-35B-A3B and Muse Glimmer and 1,010,000 for Inkling 2, when
the budget holds it beside the weights and,
unless `--disable-ane`, the largest
[Neural Engine split](internals.md#neural-engine-prefill) a dense model could
take (none once the Neural Engine refused this Mac's split twice in a row), and
otherwise as much as the budget holds beside them.
`--max-context` sets it, such as `--max-context 100K` (K is 1024 tokens, M a
million), up to what the budget holds without the split: beyond what the split
leaves, the split takes fewer channels or the GPU runs alone, with a warning.
Past the native window a model with YaRN turns it on, up to the model's limit
(below). A larger value than the budget holds stops startup with the most the
model and memory allow.

One plan sizes everything within the budget (`engine::planStreamedMemory`).
Its floors come first: the weights that load, the arenas, the runtime
reserves, the SSD cache's state staging (held while the cache takes writes),
one lane's state and the KV runway,
the stores of the parts that stream at their smallest (or at the size
`--expert-memory` or `--ple-memory` sets), and for a block-sparse
target the floors of a request whose KV is on the SSD
([KV on the SSD](#kv-on-the-ssd)). The rest goes by priority. Under auto, a MoE
target's routed experts load with their layers where that leaves KV its
allowance, and otherwise stream through a store of all that the allowance and
the PLE table's share leave ([streamed experts](#streamed-experts)); the PLE
table streams through a row cache of what the allowance leaves, up to its
share, at most the rows of every id a 128K-token prompt stages, however much
memory the budget has ([PLE table streaming](#ple-table-streaming)); KV and
the states take what remains. The allowance is the KV of a context, in the fewest pages whose
extents hold it as one request's KV capacity rounds them: a block-sparse
target's first 64K tokens, kept in memory, or `--max-context` where that is
less. A dense target's allowance is `--max-context`, so that its experts load
whole wherever that context fits beside them and stream to hold it where it
does not, or else the first 64K tokens too: its experts load whole only where
they leave that much context, so a larger budget never serves a shorter one.
Nothing in
the plan rests on the host's memory at the start: an automatic expert store's
cap is all that the budget gives it, and it starts at its floor, the chunks
above it released; the memory ledger grows it into the room the host leaves
before the engine is ready, and later as memory allows, as after giving them
back ([streamed experts](#streamed-experts)). The chunks it starts without stay
in the plan (`memory_plan.budget.host_held_back_bytes`), so that what loads
whole, the floors, the context and the KV admission keeps in memory follow the
budget alone, and a relaunch serves its first engine's context whatever the
host holds then. The automatic SSD cache gives its state staging up where that
alone would stream a part, unless the target's KV spills to it. A size of
`--expert-memory` or `--ple-memory` sets its store exactly, charged among the
floors, and the plan holds the context and KV beside it; an expert store of
that size is all its floor. `--sparse-kv-memory` sets its own part. Under auto
the plan holds them beside the expert store at its cap, and what the store
gives back while memory is short only adds room ([streamed
experts](#streamed-experts)). A size below the part's smallest store, a
`--sparse-kv-memory` beyond what the floors leave and a `--ple-memory` size for
a table that cannot stream are refused, and startup logs how each part was
sized. The arenas rest on the weights' formats and grow where a part
streams: prefill groups for streamed experts, a step's staged rows for a
streamed table. The files' headers give them for whatever streams before
any weight loads: the target's images are read reserved, without memory or a
write, which gives every projection its formats. So the plan is made before
the weights load, a model whose floors the budget cannot hold is refused
before anything loads, and the weights load once (`Weights loaded in N s.`),
with the stores the plan gives, whatever streams. An automatic store sized for
a run that spills keeps all of it as its floor. Where the run then cannot
spill (the SSD cache turns off or its KV file does not open), the weights load
once more for a store above its smallest size (`Weights loaded again`), whose
floor is then 85% of its slots; a store at its smallest size is all its floor
either way, and the weights do not load again.

A block-sparse target serves the window where its floors hold a request of
that length and the SSD cache has room for its KV, and otherwise the longest
context they hold, or the KV memory holds if that is more. `/status` reports
the bounds under `memory_plan.budget.context_bounds`: the model's `window`,
one request's KV in memory (`resident`), the longest context the floors hold
(`spilled`), the room the SSD cache has for active KV beside every lane's
state (`disk`) and the `--max-context` asked for (`asked`, 0 for the automatic
context), and in `bound` which one sets the limit (`asked`, `model`, `memory`
or `disk`). Past 128K tokens a lane's block selection shards through a decode
scratch (2.1 MB a lane up to 32, 67 MB past them); a start holds it only where
its context reaches that length, and a relaunch of a `--max-context` past it
whose plan now holds less gives it back. Where the plan reaches past 128K
only without that scratch, it serves 128K, bound by `memory`. The resident context is one a lone request takes: its KV in whole
extents beside its lane's state and what a target whose KV spills holds from
its start, the Index runway and the page tables the readers of spilled KV
allocate. A block-sparse target's context therefore follows the free space of
the cache's volume at a first start; a dense target's never does, nor does a block-sparse one's
with `--max-cache-disk 0`. A relaunch keeps its first engine's context
whatever room the volume has left since: where its plan spills, the cache
opens however little room the volume has, and each request's commitment
checks the room as it starts. The plans that size the streamed stores take
the room the volume leaves when the start begins, before the weights load.

On the Qwen families of a 256K native window, a `--max-context` past it, up to
the 1,010,000 tokens Qwen validates these models to, turns on YaRN RoPE scaling,
as Qwen describes for them: the factor is the context over the native window,
so that the stretched window is the context asked for, such as 2 for
`--max-context 512K` and about 3.81 for `1M`. Flint's full layers have no RoPE
to stretch, so its native window is its most, and a longer `--max-context`
stops its startup. Inkling 2 has no RoPE either; its own window is 1,048,576
tokens, and it is served up to 1,010,000. Qwen4-35B-A3B's native window is
1,048,576 tokens, the most Splash serves, so YaRN never applies to it, nor to
Muse Glimmer, whose window is the same and whose full layers have no RoPE,
its sliding layers rotating within their 2,048 keys. Without
`--max-context`, or at 256K or less, YaRN stays off, so
answers and the persistent cache are the native window's. The budget must
hold the context: about a million tokens of the 27B's int8 KV on a 64 GB Mac,
more of the 35B's, whose KV per token is a third of the 27B's; where it does
not, startup stops with the most it holds, which a `--max-context` of that
much then serves. The scaling is YaRN's defaults and static: every request,
short or long, takes the same factor, which changes answers at every length,
so pass more than 256K only when a request needs it, as startup says. Each
such context has its own factor, and so its own persistent cache. It scales
the target's attention RoPE alone; the draft keeps its own, which keeps its
acceptance at a million tokens. A long uncached
prompt is slow to prefill, as attention grows with depth. Past the native
window a prefill command takes fewer rows, so that its attention does no more
than a full chunk's at the native window's end, which keeps it well within the
120 s command watchdog on every supported Mac: 512 rows at a million tokens. On an M5 Max the
35B prefills a million tokens in about 45 minutes and then decodes at about a
quarter of its short-context speed, and the 27B takes about half an hour for
512K. The KV of one long request also leaves the cache little room.

Muse Glimmer's 13 full-attention layers keep every token's keys and values,
taking 6,864 bytes per token in INT8, 13,312 in BF16 or 4,160 in
[4-bit KV](#kv-cache-precision). Its 39 sliding-window layers attend to the
last 2,048 tokens. A lane reserves space for these windows even at short
contexts (387 pages or 85 MB in INT8, reported by `/status` as
`memory_plan.budget.kv_window.floor_pages`).
Its full layers read every key at every step, so that its prefill and decode
slow as the context grows. INT8 KV moves its next tokens' distributions from
BF16 KV's, and the INT8 queries `--activations auto` adds over long histories
move them further.

The startup summary and `maximum_context_tokens` in `/status` show the effective
context limit, and a block-sparse target's startup line its bounds. `/v1/models` and `/v1/models/{id}` report the same limit as
`max_model_len` and its compatibility alias `context_length`, including model
aliases. Clients can impose a smaller limit. This is a capacity limit, not a
guarantee of a fast first token for a long uncached prompt. If the model cannot
fit, startup prints a memory budget breakdown and stops.

A request fails with `capacity_exhausted` (in the server's log; a client gets
400 `context_length_exceeded`, [errors](api.md#errors)) only alone and once nothing else
holds memory it could get: every cached prefix it may take evicted, the expert
store at its floor and no write to the SSD cache in flight. Short of that it
waits, and beside other requests one of them yields instead. Its
message names what it could not allocate, its lane's KV mode (`Resident`, its
KV in memory, or `Spill`, its KV partly [on the SSD](#kv-on-the-ssd)), its
phase and its tokens, and the Metal memory outside the server's buffers then
(`device_untracked_bytes`, as `/status` reports it under `memory_audit` at
startup: 17 MB on a 64 GB M5 Pro serving Flash-Next), which the budget charges
past the runtime reserves. Only a `Spill` lane's, the one whose KV goes there,
says why its KV gave no more memory back: the SSD cache took no more of it,
where its writes stopped for the quota, the write budget or a closed cache, or
otherwise the request does not fit even with its KV released down to its floor.
A request refused at its start because neither memory nor the [SSD
cache](#kv-on-the-ssd) holds it names its lane, tokens and
`device_untracked_bytes` the same way, with what its least start needs
(`memory_needed_bytes`) and what memory has for it (`memory_available_bytes`).
A request with images is refused at its start, before it takes a lane,
where its vision scratch and image buffers, its lane's state and the KV of its
prompt through the command that writes the images' last rows cannot fit
together in what a lone request's claims take, the plan's whole KV extents
with a [streamed expert store](#streamed-experts) at its floor: building the
scratch would otherwise reclaim every cached prefix before the request failed
for its KV. The KV counted is no more than a larger `--max-memory` whose plan
keeps the same parts in memory would hold beside the images, so that among
such budgets more memory never refuses an image prompt less memory takes.
The comparison does not extend across the budget at which routed experts go
from streamed to loaded whole: above it a lone request no longer has the
store's memory above its floor to take.
Past that command the images' memory can be reclaimed, so an image
early in a long prompt does not count against the rest of it. Where its KV can go to the [SSD cache](#kv-on-the-ssd) in
less memory, it goes there instead, and is refused only where that cache
cannot take it. The images a cached prefix holds are not encoded again and
take none of that memory. Where memory has no room for the request beside
that prefix and nothing else can free any, it would let the prefix go and
encode them too: where they cannot fit then, it is refused the same way
instead, as it starts or resumes, and the prefix stays cached. Its message
names the tokens of KV that fit beside its images. The client is told the
prompt tokens memory holds the request now,
where the engine can say it and the prompt is what does not fit, and what
helps, which the log line names too: a shorter conversation, or a larger
`--max-memory` where one was set below the Mac's memory; for an image a
smaller image, a larger `--max-memory` or a smaller `--max-image-pixels`,
which bounds the scratch; never a smaller `--max-context`, which sizes no
memory a lone request lacks.

Before a start takes a lane, the engine reserves space on the host for
the RGB it requests beyond the restored prefix. Foreground requests share
256 MiB, and normal and background requests together share another 256 MiB;
where a tower that takes video loads, each limit is also one video at its
format's most larger, 1,445,068,800 bytes for Muse Glimmer, since a start
stages all of a video's groups at once: about 1.7 GB a class and 3.4 GB for
both. The reservation covers frames still due as well as pixels received,
and holds while the start waits for a lane or for memory. It ends when the
lane takes the images or the request ends, including cancellation. It is
host memory outside `--max-memory`, which bounds Metal allocations, and apart
from the model buffers, frames in transit and the server's decoded image
cache. See [images and PDFs](api.md#images-and-pdfs)
for the overload and size errors.

### PLE table streaming

The PLE n-gram table of Qwen3.8-Flash-Next and Qwen4-35B-A3B
(`per_layer_token_embd.weight`: Flash-Next's 320M rows of 160 values, 28.8 GB
in IQ4_NL, and Qwen4-35B-A3B's 160M rows of 128 values, 11.5 GB in IQ4_NL;
other row widths come from GGUF metadata;
an MLX checkpoint's is its shards `ple.ple_embedding.ngram_embedding.shards.N`
of quantized rows, each row read as its codes, scales and biases; a Model
Optimizer checkpoint's, such as RadixArk's, its shards
`ple.ple_embedding.ngram_embedding.shard_N` of E4M3 values, each row built
as it is read into the bf16 of its values times the table's `weight_scale`
(read once at start, so a row is one read), 256 bytes a row, as
Qwen4-35B-A3B's FP8 release's is; Qwen3.8-Flash-Next-FP8's,
of rows of 160 values, BF16 rows as stored)
is read by a handful of rows per token: 16 per position, eight heads each of
the 2- and 3-gram hashes of the token and the tokens before it. With
`--ple-memory auto`, the default ([memory and context](#memory-and-context)),
or with `--ple-memory SIZE`, such as `--ple-memory 2G`, the table stays in its
GGUF on the SSD: no `ple.bin`
image is written, and the weights shrink by the stored table size. Startup
memory requirements also include the cache and Metal staging buffers. The
rows each command gathers are read through a host cache with a SIZE-byte
cache and working-memory reservation, auto's share of the budget: at most
the rows of every id a 128K-token prompt stages, 2M rows, 237 MiB with
Flash-Next's 90-byte IQ4_NL rows. A BF16 or F16 table streams as stored,
320 bytes a row on Flash-Next and 256 on Qwen4-35B-A3B (the gather rounds F16
values to bf16), so auto, which reserves rows by count, reserves about 1.9
times the bytes of a Q8_0 table. The cache hits only rows read before, and a request
reads few distinct rows (a 128K-token prompt about 1.1M): caches from
256 MiB, which no run filled, to 2 GiB hit as often, while each GiB more of
the expert store makes a 24 GB Mac decode 11-23% faster, so the experts take
the rest, and the KV and its caches what they leave: auto streams the table
however much memory the Mac has.
The engine refuses a SIZE that holds no row, and a SIZE that holds the
whole table loads it with the weights instead, as `--ple-memory off` does. A
table whose rows the GGUF does not store as the gathers read them (NVFP4,
which the loader rebuilds, or any table of a rotated GGUF) loads with the
weights, and the engine refuses a SIZE for it.
The reservation holds the buffer each thread that reads rows (the 32 readers
and the one that stages) reads a row's blocks into, 16 KiB for rows up to
8 KiB. It is not a strict bound on host allocations: prefetch scratch,
excess vector capacity, job metadata, allocator overhead and reader stacks are
additional, and oversized stages grow their scratch. Other models ignore a
size with a warning.

- A step's rows are staged before its PLE layer gathers them: the CPU copies
  each distinct row the step reads once into a small Shared buffer of the
  step's scratch, from the cache or, for the rows it lacks, with row reads
  by the engine's 32 SSD readers, which streamed experts share (`SsdReaders`,
  `runtime/model/SsdReaders.hpp`), and the staging thread itself
  (`SparseRowStore`, `runtime/model/SparseRowStore.hpp`). A GGUF's row is one
  uncached (`F_NOCACHE`) read of the 4 KiB blocks it lies in (90 bytes for
  IQ4_NL, 170 for Q8_0). An MLX checkpoint's row reads its codes so, and its
  scales and biases, which lie in planes of their own, the same way, so that
  a row is three reads of the SSD. With `--ple-file-cache on` or `auto` every
  piece of a row, a GGUF's or an MLX checkpoint's, reads through the file
  cache instead, so that the pages of the rows read stay: a row read again,
  by this server or by one started later on the same files, is a copy of them
  rather than SSD reads. Those pages are the system's file cache, outside the
  process, `--max-memory` and the plan, and come in a row at a time as rows
  are read. macOS takes them back by age with the other file pages, without
  writing them, while the file cache is above its floor
  (`vm.vm_page_filecache_min`, which macOS moves with its memory); below it,
  it compresses other memory, the engine's too. So `on` reads through the
  cache while macOS reports normal pressure, and `auto` only while its
  file-backed pages are also at or above the floor, sampled every 100 ms while
  rows are read; otherwise rows read uncached, and the pages kept stay for
  macOS to take back. `auto` reads so only a table whose rows are built from
  planes, an MLX checkpoint's, on a Mac of 48 GB or more (`tableFileCacheOf`),
  and a table of rows as stored, a GGUF's or a checkpoint's 16-bit or E4M3
  one, or any on a smaller Mac, as `off`: such a row is one read, which its
  cached pages did not make faster (Qwen4-35B-A3B UD-Q4_K_M on an M5 Max and
  a 48 GB M5 Pro),
  and on a 36 GB M5 Max, over one server's 33 agent turns of MLX 4-bit, the
  table's kept pages made macOS compress 2.0-2.5 million pages against
  0.25-0.32 million uncached, with the floor test letting the reads through.
  On a 48 GB M5 Pro the same sessions compressed 0.23-0.71 million pages
  against 0.09-0.10 million uncached and took no clearly less time a step,
  where a server started for each request took 2-3% less, and under macOS's
  warning and critical memory pressure its outputs were those it gave at
  normal pressure; so `auto` is the default. Once macOS reports pressure
  (warning or critical) the table's kept pages are dropped, once as it starts
  (`CachedSpans`, `runtime/model/WeightSource.hpp`), and rows read as before
  once it reports normal pressure again. Off, rows read uncached and nothing
  is dropped. Either way the bytes read are the same, and the gather
  then reads the rows with the table's own kernel, so a row's values are
  computed exactly as from the table.
- A prefill knows its rows on the CPU, and a host step of its command
  stages them before its PLE layer while the GPU waits, so that the engine
  goes on answering the server while a slow volume reads them. A decode
  cycle's rows are those of the draft's proposals, which only the GPU has:
  the verify hashes them on the GPU, and a host step of the same command
  stages them between the hash and the gather while the GPU runs the
  cycle's work before the PLE layer (its RoPE tables and embedding, the
  streams' start and layer 0), keeping the GPU awake through the stage
  ([Streamed experts](#streamed-experts)).
- A prefill command reads ahead the rows of the prompt tokens that follow its
  rows, as many as a command holds, from its last stage on; the next
  command's first stage finds them cached or finishes what is still in
  flight. A read ahead runs only while no stage or expert load reads.
- A row enters the cache only after the file was found unchanged since it was
  read. The table is read from the source its metadata was parsed from, so a
  new file at its path changes nothing; a write to that file, a failed read
  (after one retry) or a short file fails the command that requires those
  rows in its stage. The engine stops as it does for a weight read error, and
  the server starts it again. A row a read-ahead fails to read is dropped,
  and the stage that needs it reads it again.
- The cache counts as fixed runtime memory in the plan
  (`streamed_table_bytes`): the governor charges it beside Metal's
  allocations, and the startup memory audit bounds it by the plan and counts
  it toward the hard budget beside Metal's footprint since the weights that
  serve began to load. It is not released while idle.
- Once the weights that serve loaded, before the engine is ready, the engine
  writes every page of the cache's rows, ids, recency links and index
  (`SparseRowStore::commit`), so that the cache holds all of its host memory
  from the start: the host memory the engine measures from then on, which
  the start's checks and the expert store's growth go by, counts the whole
  cache rather than the rows read so far. Auto's cache takes its share at
  most; a `--ple-memory` size takes all of it. Stages and prefetches allocate their
  working memory as they run.
- `/status` reports it under `streamed_table`: the table and its bytes, the
  cache's size, capacity, rows and evictions; per use (`prefill`, `decode`)
  its stages, requested and distinct rows, hits, reads, hit rate, the stages
  that read rows (`read_stages`), those of them that read any through the
  file cache (`cached_stages`) and the rows read so (`cached_read_rows`), and
  stage latency (`stage_ms`); the reads' bytes, retries, errors and latency
  (`read_ms`); the prefetches; with `--ple-file-cache on`, or `auto` where
  it reads so, `file_cache`: the bytes of the table's files it reads,
  whether they read through the file cache as last sampled, the samples of
  the host and the drops of their pages under pressure (`null` otherwise);
  and `poisoned` with the `failure`. A latency is
  a histogram in milliseconds: `p50`, `p95` and `p99` (within a factor of
  two), `max`, `total` and `samples`.

### Streamed experts

Where memory cannot hold every routed expert of a MoE target beside the
context (`--expert-memory auto`, the default,
[memory and context](#memory-and-context)), or with `--expert-memory SIZE`,
such as `--expert-memory 16G`, its routed experts stay in their files on the
SSD, and a store holds as many of them as fit (`ExpertStore`,
`runtime/model/ExpertStore.hpp`): the weights shrink by the routed experts'
bytes, and the store counts in their place at its cap
(`target_weights_bytes` and `host_held_back_bytes`). Under auto its cap is
all that the plan leaves the experts; it starts at its floor, the chunks
above it released, which it takes as memory allows, and gives memory back
down to its floor while requests or the Mac need it
([memory and context](#memory-and-context)). The floor is every slot when KV
can spill to the SSD cache, else 85% of them. With `--expert-memory SIZE`
the store is exactly SIZE bytes, its slots, staging and tables, rounded to
whole slots and chunks, which startup says where they differ: its cap and
its floor both, so it neither grows nor gives memory back, and the context
and KV take the rest of the budget. A SIZE below every expert
streams them even where memory holds them all. A store holds at least a
layer's experts of each format mix and every expert of a layer whose mix no
other layer shares; the engine refuses a SIZE below that, and `--expert-memory
off` loads every expert, as a SIZE that holds them all does.

- Each MoE layer of a command loads the experts its rows route that are not
  resident: after the layer's routing, a host step of the command claims
  slots for them, recycled by adaptive replacement (ARC: the experts decode
  steps route again stay while the others pass through, and those of a load
  that routes nearly every expert of a block, a long prompt chunk's or a wide
  decode step's, go first), and reads them from their
  files into a staging of a decode cycle's experts on the engine's SSD
  readers, and a repack kernel writes them into their slots before the expert
  passes over them run. A load of at most 32 rows (a decode step's under
  `--verify-rows auto` up to 24 lanes, or a prompt chunk's) is one such
  round; a longer command's loads, a decode step's past 24 lanes and a
  `--verify-rows all` step's of five lanes or more among them, take as many
  rounds as its rows may route experts, each staging half of the staging
  while the other half is read ahead. The kernels find every routed expert
  through a table of its slot and the chunks that hold its slots, so resident
  experts, one chunk of every expert, and streamed experts run the same
  kernels.
- For ordinary block weights, grouping puts the tiles of resident experts
  first and those a load brings last (their slot-table entry is marked absent). Every
  command's expert passes over the resident ones and the shared expert, each
  of its chunks', run while its load's first host step reads from the SSD, on
  the grouping's copy of the slot table; the passes over the experts it
  brought and the combine run after the repack, through a second table of the
  slots the load routed, which the host step writes and the GPU reads no
  earlier. Outputs are bitwise the same: each expert's tiles, their kinds and
  the combine order do not change.
- [oQh v2](models.md#oqh-v2) uses the same store and slot tables. The store
  keeps signs and row scales in memory and counts them against its budget.
  Each miss reads gate and up together, then the down weights. The GPU
  reorders the packed tiles into the same layout as resident experts.
  Each layer runs one group of selected experts after the load finishes.
- An expert's rows a GGUF stores as they are are read straight into the
  staging (`F_NOCACHE`, widened to whole 16 KiB pages, which the kernel reads
  without the buffer cache: an M5 Pro reads 460 KiB pieces from four threads
  at 9.3 GB/s instead of 8.1, with less than half the CPU).
- With `--expert-file-cache on` the reads a decode step waits for, though
  not its read-ahead and no prefill's, go through the macOS file cache while
  macOS reports normal memory pressure, from the same files opened a second
  time: an expert the store gave up and a step routes again is then a copy of
  pages macOS kept instead of an SSD read, which helps where the store is much
  smaller than the experts a conversation routes. The pages are outside
  `--max-memory` and can approach the size of the expert files; macOS takes
  them back as other file pages, and under memory pressure the server drops
  them and reads uncached until it passes. A read that finds no page costs
  more than an uncached one, so it is off by default.
- An MLX checkpoint's experts are read the same way as the checkpoint stores
  them: each projection's codes, scales and biases, nine ranges an expert,
  and the repack kernel builds the slot's planes from them, bitwise those of
  the expert loaded whole. Experts a checkpoint stores otherwise (NVFP4 or FP8
  with a tensor scale, FP8 with block scales, integer codes with zero points,
  affine codes with F16 scales and biases, which load rounded to bf16,
  16-bit rows loaded in another format, rows the image permutes) are
  built on the CPU. At the
  engine's 32 readers an SSD reads these ranges by their bytes: one range an
  expert reads within 3-12% of nine on a 48 GB M5 Pro and a 24 GB M6, so an
  MLX target streams at its experts' bytes, 3.1 MB an expert for
  `mlx-community/Qwen3.8-Flash-Next-4bit` against 1.4 MB for the Q2_0 GGUF.
  That checkpoint serves by its Hub name (`splash serve --model
  mlx-community/Qwen3.8-Flash-Next-4bit`, its DFlash2 draft chosen as for the
  GGUF), its experts and PLE table streamed by default on a Mac that cannot
  hold its 104 GB.
- While the GPU repacks a round or runs a layer, the next round's experts or
  the next block's likely experts are read ahead: those the next block's
  router picks from this block's input in a load of a cycle's rows; after the
  last repack of a load that routes nearly every expert of its block, one more
  host step reads as many of the next block's as the staging holds. A load takes the read-ahead over without
  waiting for its reads of experts it does not route unless the round needs
  their staging places, and a read ahead of an
  expert no load routes may fail without failing anything. A decode step
  loads and predicts only the experts its lanes' rows route, none of a row of
  no lane ([Drafts](models.md#drafts)); the selector writes those rows before
  the step's load.
- Experts of one format share their slots, held in chunks, each a buffer of
  its own of at most the device's largest buffer (`maxBufferLength`). One
  chunk holds each format's floor: under auto every slot when KV can spill
  to the SSD cache, else 85% of them, or every slot of the store
  `--expert-memory SIZE` sizes;
  the rest lie in chunks of about 1 GiB
  (more where they would take more than 47, since the expert kernels' address
  table holds at most 48 chunks), the last of fewer slots; a floor larger than
  the device's largest buffer takes the elastic chunks it needs too. The kernels
  reach the chunks through their GPU addresses, which the backend writes for
  each expert dispatch as it encodes the command, and makes them resident for
  that dispatch's encoder rather than for every command on the queue
  ([Residency](internals.md#residency-and-kv-extents)). Chunks are few
  because each one a decode encoder makes resident costs GPU time: 36 chunks
  of about 512 MiB cost a streamed decode cycle 2.3% of its GPU time on the
  M5 Max, about 0.065% a chunk. A store whose floor is all of it has no
  elastic chunk. With a floor of 0.85, a format that starts at its cap has
  about one elastic chunk per 6.7 GiB of its slots (0.15 of them, in chunks of
  about 1 GiB), one where they are less, so a 17.2 GiB store, a floor and 3
  elastic chunks, costs about 0.25%; one that starts below its
  cap has as many of the cap's chunks as the slots above its lower floor take,
  at most 7 in a store under 6.7 GiB. A size of one block (layers in formats
  of their own) is one chunk of every expert.
- A load of a cycle's rows keeps the GPU awake through its host step
  ([Host steps](internals.md#host-steps)), so the work after a load starts at once and at
  full clocks rather than after the GPU's wake-up.
- A prefill command runs a group of up to four chunks of 2048 rows layer by
  layer, so each layer's experts are read once for all of them, a prompt's
  with images too. Since every command reads nearly all of each layer's
  experts however few its rows, short prompts ready together share one
  command, and one that would take longer than G (`--decode-gap`, 500 ms by
  default) runs in passes over the layers, each its own command of about G:
  other requests' decode steps run between passes, and requests that arrive
  meanwhile start and join the next command, or, at a higher priority, give
  this one up, which starts again after them. A cancel of a command's only
  request waits for one pass at most, one of several for the command's last. A pass reads its own
  layers' experts, so passes add no reads; a command that starts again reads
  its passes' layers again ([Admission and eviction](internals.md#admission-and-eviction)).
- A load checks its files unchanged after it read them. A read is tried once
  more when it fails. A load that fails (a routed expert cannot be read, or
  a file was written) fails its command, and every later load fails too.
- The chunks above the floor are elastic. Where a request in service needs
  memory the engine's limit refuses, the engine takes what can go in one
  fixed order ([admission and eviction](internals.md#admission-and-eviction)):
  cached prefixes nothing in use holds that leave memory at once, by the
  cache's order; the caches the model rebuilds; the cached prefixes that
  first need a copy on the SSD cache, whose writes it waits for rather than
  take what follows; on a target whose KV can stay on the SSD cache, the
  memory of [spilling requests](#kv-on-the-ssd)' pages of its priority or a
  lower one, then that request's own spill; then the store's last chunk, one
  at a time; and only then anything in use. A start, optional work and memory
  the host refused never take a chunk. When the host runs short of its 1 GiB
  margin, the engine gives it cached prefixes and the caches the model rebuilds,
  never a chunk; macOS's warning alone takes nothing. A chunk given back keeps
  its experts that fit: they are copied to free slots below it, the experts the
  slots' recycling would recycle first evicted to make room, and later steps
  read the evicted ones from the SSD again. Under macOS's critical pressure the
  engine gives the Mac, each second, the 1 GiB margin and what requests the host
  refused wait for, in the same order, every spilling request's pages and store
  chunks above the floor among them, never the store below its floor.
- The store's cap is a reservation the engine repays: between commands, the
  store tries to take one chunk back, one it gave back or started without,
  its slots empty, once 30 s have passed since its last try and since a
  request's claim last went unmet or took a chunk, a prefill between its
  passes, a spilling request's pages, its own spill or something in use (a
  request the cache served does not count), as long as no request waits for
  memory and the weights are not released. The chunk takes memory `--max-memory`
  leaves free, which needs normal pressure and 1 GiB to spare beyond the chunk;
  for what that lacks the engine evicts cached prefixes that leave memory at
  once, only when they cover it, never one in use, the prefix the newest
  conversation resumes from or those that requests waiting to start would resume
  from. A chunk such prefixes pay for whole comes back under macOS's warning too
  while the host keeps its margin. A prefix that would first need a copy on the
  SSD cache stays; the engine copies such prefixes ahead for what the chunk
  lacked, so a later try finds them free to go. A store a burst shrank thus
  comes back a chunk per 30 s once requests stop going short, even when the
  burst's KV, cached, fills the room. Each chunk given back or taken back logs a
  line (`Expert store gave back`, `Expert store took back`). Elasticity serves
  concurrency, the prefix cache and the rest of the Mac; the advertised context
  is planned with the store at the cap the engine's limit gives it and does not
  change.
- The store's live chunks and staging are released while idle with the
  weights and restored with them: its floor and staging, as the request
  waiting needs them; its elastic chunks come back afterwards as above, a
  chunk at a time ([Weight loading](internals.md#weight-loading)).
- `/status` reports the store under `streamed_experts`: its bytes at its cap
  and at its floor (`cap_bytes`, `floor_bytes`, counted as `--expert-memory`
  counts them), its live chunks and those at the cap (`chunks`,
  `cap_chunks`), the chunks it gave back and took back (`shrinks`,
  `regrows`), its live chunks' bytes (`arena_bytes`) and staging bytes, its
  live slots (the live chunks, bytes and slots are zero while the store is
  released), its experts and those resident;
  per use (`prefill`, `decode`) its loads, the distinct experts they routed,
  those read and of them those read ahead, the experts read ahead whole, the
  hit rate, the bytes read and the host steps' round trips, one per round
  (`host_steps`: `pickup_ms`, `work_ms`, `resume_ms`); and the `failure` that
  stopped it.

### KV cache precision

Select the target KV format when starting the server:

```bash
splash serve --model mlx-community/Qwen3.8-27B-4bit --kv-format bf16
```

BF16 avoids target KV quantization, uses approximately twice the target KV
memory, and can be slower at long contexts. Model weights are unchanged. Restart
to switch formats. Omit `--kv-format` or use `--kv-format int8` for the default.
The [SSD cache](#ssd-cache) supports every format, preserving their stored
bytes without further quantization. Each format has its own
[persistent cache](#persistent-cache).

To use 4-bit KV with Muse Glimmer 1.5, from a GGUF or a
[checkpoint](models.md#muse-glimmers-checkpoints), pass
`--kv-format q4_gs32_zpf16` when starting the server, here with its INT4 GGUF:

```bash
splash serve --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --kv-format q4_gs32_zpf16
```

In the 13 full-attention layers, each group of 32 key or value dimensions
shares an FP16 scale and offset. Each layer takes 320 bytes per token,
down from 528 in INT8. The 39 sliding-window layers and the DFlash2 draft
use BF16. At short contexts the larger windows can outweigh the savings
in the full-attention layers.

`--kv-format nvfp4` stores Qwen4-35B-A3B's KV in the 4-bit format the model was
trained with (quantization-aware): each block of 16 dimensions of a key or
value head holds 16 E2M1 codes and one E4M3 scale computed from the block, with
no global scale. Its full-attention layers take 576 bytes a token each against
INT8's 1,040 (6,400 B a token over its 10 layers with the block index's keys,
which stay BF16, against 11,040 B), so the same KV memory holds about 1.7 times
the context. The DFlash2 draft's own KV stays BF16. The server refuses a
4-bit format on any family other than the one it belongs to.

On M5 and later Macs, whose GPUs multiply int8 at twice their bf16 rate, INT8 KV
also quantizes the attention queries to INT8 where each split of dense attention
reads at least 8 pages of 32 tokens. Prefill chunks of about 225 tokens or more
take INT8 queries even with no history. A decode step takes them for all its
requests once one of them has about 7K tokens of history, or about 3.6K where
the step gives a request more than eight rows. `--activations bf16` keeps the
queries bf16 with any KV format.

### State precision

The linear-attention (GDN) layers of the targets carry a recurrent state,
which every lane holds and every cached state keeps, in memory and on the SSD.
A cached state stores it as int8 codes, each block of 32 values of a row with
a bf16 scale, whatever format the lanes run in: 47 MiB a state for 27B instead
of 153 MiB in FP32, 20 MiB for 35B instead of 64 MiB, so memory and the
[SSD cache](#ssd-cache) hold 3.25 times as many cached states. A restore
decodes the codes into the lane's state, so a cache hit continues from a state
a little off the one it cached: restoring 40 cached prompts of code, chat and
agent transcripts changed 27B's next-token distributions by a mean KL of
1.1e-4, below the 1.5e-4 by which a cold run of the same prompts already
differs from a restore of its own state, and the error does not build up over
a conversation's successive hits.

`--cached-states exact` keeps a cached state in the running state's format
instead, as 1.6 did: a restore is the state it cached, bit for bit, and a
cached state takes as much memory and SSD as a lane's state (153 MiB for 27B in
FP32, 81 MiB in BF16). A request such a state serves still computes the rows
past it in chunks of their own, and its draft's context comes back from the
4-bit window every cached state keeps, so its output need not repeat a cold
request's ([drafts](models.md#drafts)). The default, `--cached-states int8`,
stores the codes. The two keep their caches apart on the SSD, so switching starts the persistent
cache cold. Restart to switch.

Select the running state's storage when starting the server:

```bash
splash serve --model mlx-community/Qwen3.8-27B-4bit --state-format bf16
```

BF16 halves the recurrent state each lane holds, and a decode step reads and
writes half the state. The kernels compute in FP32 either way and round the
state to BF16 where they store it: at the end of each prefill chunk, at each
state a chunk captures inside it (a replay point, junction or checkpoint), and
at the end of each decode step. Where a prompt's chunks end and its states are
captured changes a state's last bits in either format: a GDN scan in blocks
starts them again there, and BF16 rounds the state
([sampling](api.md#sampling)). Cached states take the same codes in either
format, and the SSD cache keeps them for both, unless `--cached-states exact`
keeps them in the running format. Restart to switch formats. Omit
`--state-format` or use `--state-format fp32` for the default, the precision
the models' configurations ask for.

### SSD cache

The SSD cache keeps cached prompts on the SSD when memory runs short. Evicted
KV pages and request states that a later request could resume from are written
to the SSD, and a request that matches them reads them back instead of
computing that part of its prompt again. Without it, a request that runs out of
memory cannot keep its progress checkpoints and replays its prompt after each
suspension. It does not raise a dense target's context limit; a block-sparse
target keeps the KV of its long requests there ([KV on the SSD](#kv-on-the-ssd)).

While memory runs short, the cache also copies each conversation's newest
restore point at least 2048 tokens deep there ahead of need, the state its next
turn resumes from and the KV of the prompt up to it, while its memory copy
stays. It does so while a reclaim has reached cached KV or a state that had no
copy there within the last minute: 10 s after the point was published, once
its request has ended, unless the conversation has gone on from it by then, so
a step of a tool loop that goes on within that time costs no write. A point
that falls due while memory is not short waits, and is copied once memory runs
short if it is still its conversation's newest. When memory runs short again,
that conversation leaves memory at once instead of waiting for its writes.
Without memory pressure the cache writes nothing ahead, so a Mac whose memory
never runs short spends no SSD writes on it. Nothing else is copied ahead: not
the KV a reply adds past the point, which no state resumes from, a shorter
prompt, which is quicker to compute again, or a progress checkpoint, the state
where a response's generation ended among them
([API](api.md#output-limits-and-streaming)). These copies take only the room
the cache has free beside its other copies and the
room spilling requests hold for their KV: they give up no copy, a point that
room cannot hold is not copied, and a full cache gives up copies no state
needs first, then old history and copies of what memory still holds. They wait while the cache reads a prompt back, writes
what memory needs now or writes a spilling request's KV, and while a request
waits for that memory, and take at most a quarter of its writes in flight. The
[persistent cache](#persistent-cache) copies points by progress instead,
whether memory has run short or not and while their requests run too, and makes
room for them only from copies no state needs, history and conversations memory
has let go that no request has used for six hours. A model whose
states hold no bytes, Gemma 4 served without a draft, keeps every state in
memory, so its history is always also in memory: there a copy ahead takes the
SSD copy of such history too, and the window parts of its tail with it, so a
conversation that goes on keeps the tails of its newest points rather than of
every point it passed.

Once a conversation goes on, the restore points of its earlier turns are
history. As they leave memory the cache writes a conversation's first one and
then one per 8K tokens of it (`--cache-history-spacing`), while it has room for
them, and lets the rest go unwritten: a turn regenerated or edited there
recomputes from the nearest one written, at most about that many tokens. A
smaller spacing, from 4K, recomputes less and writes more to the SSD.

`--max-cache-disk` sizes it. The default, `auto`, holds at most a quarter of
what its volume has beyond the space it keeps free (10 GiB, or 5% of a volume
smaller than 200 GiB), its own files counted, and at most 32 GiB. A size such
as `16G` is held as given while the volume keeps that space free, so on a
volume of its own the cache may take all but that. Free space is what `df`
reports, without the purgeable space the Finder counts. The engine measures it
twice a second and whenever a write finds the volume full: as other files fill
the volume the cache shrinks, giving up its oldest copies the way a full quota
does, and it grows back as they go. Several servers on one volume each settle
under `auto` at a share that leaves the free space above the floor, and with
sizes take its room in turn, down to the floor. A size keeps no margin above
the floor: while a local snapshot, such as Time Machine's on the startup disk,
keeps the blocks the cache frees, the copies it rewrites can take free space
below the floor, as far as a full volume, before the snapshot goes. Off a local
volume, such as a network share, the quota alone is the limit. `0` turns the
cache off. A full cache gives up first the copies no state needs, then
history (states a conversation's later turn superseded) and the copies of
what memory also holds together, the least recently used first (a request
uses the copies of the prefix it resumes, K/V and states), and the only
copies of conversations' newest restore points last: a copy of what memory
holds costs nothing now, but its page is written again when memory lets it
go, and history costs only a request that goes back that far, so the two go
together, the older first. A write takes room only from what is worth less than what it
writes: a point's copy takes the copies of points used before its own, never
those of a conversation used later; with nothing worth less left the write is
refused and what it was for leaves memory without a copy. It keeps the only
copy of the prefix the newest conversation resumes from and of those that
queued or running requests will resume from: only a spilling request's KV
displaces them.

The quota counts what the cache's files keep on the volume: for each cached
state and each part of a KV page's copy, the 16 KiB pages its bytes fill. A
model with sliding-window layers copies a page in two parts, each in a file of
its own whose slots are its size: its base part, the other layers' KV, and its
window part, the windowed layers', which a copy gets only while the page's
block holds its window unit; a window part no point's tail needs is the first
copy a full cache gives up. A page past every window is copied as its base
part alone, for Flint 14 of its 49 layers, 464 KiB where both parts take
1.59 MiB, so the same quota holds 3.5 times as many tokens of such pages as of
whole ones, and for Muse Glimmer 13 of its 52, 224 KiB where both take
880 KiB, 3.9 times as many. A slot a file frees gives its blocks back to the volume, so a
file's length (`ls -l`) can pass the quota while the space it takes (`du`)
stays within it, beside what APFS allocates past the files' ends as they grow
and keeps until it drops it on its own: about 16 MiB past a file that grows by
many small writes, and a few percent of one that grows by a few large ones
(15.8 MiB past two 153 MiB states, the 27B's before cached states took int8
codes; 29.6 MiB past both files, 451.5 MiB long together, in another run).
That needs a volume that takes a file's freed blocks back, as APFS does; on
one that does not, such as HFS+ or exFAT, the files keep the blocks of the
slots they freed, which the cache's limit counts as its own, and the log says
so once.

State writes stage through a buffer of one state (20 MiB for 35B, 47 MiB for
27B) that the memory plan sets aside within `--max-memory`; on a 24 GB Mac
serving 27B that costs about 1,500 tokens of context, the KV of 46 pages.
A size sets it aside whatever it costs, as before, and a quota too small for
one state leaves the cache off.
`auto` sets it aside only where the memory plan holds the model and the
requested context beside it, and gives it up to the
[Neural Engine split](internals.md#neural-engine-prefill) where the plan holds the split
only without it; otherwise startup says why the cache is off, and the plan is
as without it. Memory alone decides this, so every start of a dense model on a
Mac advertises the same context, whatever room the disk has; a block-sparse
target's follows the room for its KV
([memory and context](#memory-and-context)). The disk decides only whether
the cache's files open: `auto` opens them only where its limit, a quarter of
what a local volume has beyond the floor, would hold two states and 1 GiB of
KV, on the volume of every place the cache may keep its files. A relaunch
whose plan spills opens temporary files whatever room their volume has, as
the first engine's context it keeps may rest on them. Where no files open,
startup says why the cache is off, and the staging stays unused.

A write that finds the volume full while it shows room beyond the floor met a
limit the engine cannot see, such as a volume quota, or a volume that filled
and freed again before the engine measured it. Once a second write does, the
cache keeps within what it holds, serving and replacing its copies within that
until the server stops, and the log says so once. Off a local volume a second
write that finds the volume full does the same.

`--max-cache-disk-writes SIZE` sets a write budget that spares the drive: the
most the cache writes a day on average, such as `200G`, at most a quarter of a
day's at once. It is off by default, when every write the cache needs goes
ahead. Once set, it is a cap: while it is spent the cache writes nothing, no
state, no KV page and no restore point's copy, and keeps to memory as with
`--max-cache-disk 0` until the budget has refilled to an eighth of a quarter of
a day's, 45 minutes of its refill (640 MiB for `20G`): a spent budget is a
read-only spell, not a gate that lets one write through each time the refill
brings the balance back to zero. Meanwhile the state staging the plan sets
aside for the cache's writes is given back, so memory holds as many states as
with `--max-cache-disk 0`; it comes back when the budget reopens. What leaves
memory then is
dropped, a conversation's newest state and a suspended request's progress
checkpoint included, and so is a state on the SSD whose prefix would need KV
pages written to stay whole; what the SSD holds is still read. So while the
budget is spent a conversation that leaves memory loses what had not reached
the SSD, its newest turns first, and resumes from its last point that did,
computing the turns since again. A write starts
only while the budget is open, never while it is overdrawn, so the cache writes
at most the budget and one write. Only a request whose KV spills to the SSD writes past it, once
admitted ([KV on the SSD](#kv-on-the-ssd)). Each server process has a budget of
its own that every start begins with a quarter of a day's of. A quota smaller
than the working set can cause repeated reads and writes.

Startup prints one line: where the files are, the limit and why, the write
budget when one is set, and that `--max-cache-disk 0` turns the cache off.
`/status` reports under `disk` the quota (`capacity_bytes`), what the volume
leaves of it now (`limit_bytes`), what its copies count of it (`used_bytes`,
of which the KV pages' `kv_bytes` over `kv_blocks` pages), what the files
keep on the volume by the same count (`file_bytes`),
`volume_available_bytes`, what holds writes back (`writes_gated`: `no`,
`budget`, or `closed` once a file stopped taking writes),
`write_budget_bytes`, the bytes the cache's next writes may take now (while
`writes_gated` is `budget`, negative by what the budget lacks of the level it
reopens at), and `writes_deferred_ms`, how long writes held back for SSD reads a step
waited for. Without a write budget `writes_gated` is
never `budget` and `write_budget_bytes` is 0. A cache the start asked for that
is off, as on a volume with too little room beyond the space it keeps free,
reports why in `off_reason`, the words of its `SSD cache off` line; absent
while it is on, or set Off. `written_last_hour_bytes` and
`written_last_day_bytes` are the cache's write rate: what its writes took over
the last hour and the last day the Mac was awake, counted as the write budget
counts them, with a budget or without. The day's bytes are the number to set
`--max-cache-disk-writes` from and to hold against the drive's rated
endurance; 24 times the hour's projects them for the load of the moment. Each
is exact to a minute, and a server that has run for less than an hour or a day
has written all of its count. `written_by` splits what the cache wrote by
class: states, each counted at its size as its write starts, failed ones too,
and KV pages demoted and KV pages copied ahead, and of those pages the window
parts of a model with a sliding window, each counted as its write lands at what
its slots count. So its sum is close to but not `written_bytes`, which also has
a spilling request's writes through and counts each write in host pages when it
is submitted, failed ones too. `kv_rewrites` counts the KV pages written again
after a full cache gave their copy up while memory still held them. `/status`
also counts the KV pages copied ahead (`kv_copies`), and under `write_behind`
the restore points queued for their copies, the one being copied among them
(`waiting`), copied (`durable`), gone on from first (`unneeded`) and not copied
for want of room or a file that takes writes, or left at a clean stop while the
write budget is spent (`refused`). An idle engine can report points queued. Without the persistent cache a point is copied only while a reclaim
has reached cached KV or a state with no copy on the SSD within the last
minute, 10 s after its publication once its request has ended; otherwise it
waits for memory to run short, which may never happen, and is not work the
engine owes. With the persistent cache a point is written once it falls due,
2,048 tokens past its conversation's last point written or being written, and
the newest at a clean stop (up to 6 s), so there `waiting` is SSD work still to
come and the newest point of each conversation short of that.

Restarts recompute everything unless `--persistent-cache` is on (see
[persistent cache](#persistent-cache)); otherwise the cache keeps evicted KV
pages and states for the session only, in temporary files whose space returns
when the engine exits.

### Persistent cache

`--persistent-cache` keeps the SSD cache across restarts of the same model, so a
restart, an upgrade or a crash keeps conversations' prefixes; an upgrade that
changes what the namespace digests (below), such as a weight image's size or
the format a tensor loads in, starts its cache cold once, and one that only lays
out images of the same sizes, headers and formats anew keeps it. Every
model's cache starts cold once after an upgrade to the cache's format 3, whose
keys are rotated by RoPE frequencies computed as each model's reference
implementation computes them (`rotaryInverseFrequencies`): the earlier rule,
one fp32 power, was an ulp away in up to 25 of a table's frequencies, which
turned a pair up to 2^-4 rad otherwise near position 1M. It follows
`--max-cache-disk`, which sizes it as it does the SSD cache; it needs the SSD
cache, so a start with `--persistent-cache` and `--max-cache-disk 0` is
refused.

Files live in `~/Library/Caches/Splash/prefix-cache/<namespace>/` (mode 0700;
`--cache-dir` sets the root, which the engine keeps out of Time Machine when it
creates it). The namespace digests the weights' manifest, the KV and state
layouts, the YaRN factor (of a `--max-context` past 256K), `--activations bf16` and the
cache format, so no model reads another's cache and a start with `--activations bf16` never
restores what one with `auto` computed, or the other way round (`auto` adds no line of
its own). The manifest names each image's path, declared size and
header, the format each of its tensors loads in (so a model's 16-bit projections loaded
under `--weights auto` and under `--weights original` keep two caches, and a model without them one), and the SHA-256 of the assembly's `model.json`, which records the
resolved sources and each linked file's path, size, modification time and digest
([Installation](internals.md#installation)). The manifest leaves out the images
whose plan marks them as computing nothing a restore point holds (`gguf::Image::cacheFree`): a
Gemma 4 MLX checkpoint's output head and its MTP drafter's images, so a start with
`--output-keep-list`, `--mtp-keep-list`, another `--mtp-precision` or `--mtp-depth off` reads the
cache of one without them. One engine holds a directory at a time;
another waits 20 s, then uses temporary files, as
`auto` does when the root's volume is not local or leaves the cache too little
room.
One limit, the quota or what the volume leaves, bounds the whole root, and this
cache may use all of it: other models' caches nobody holds count against it,
and while the root holds more, as this cache grows or the volume fills, those
caches are removed, the least recently used first, before this one gives up a
copy of its own. So two namespaces of one model, such as an `auto` start's and a
`--activations bf16` start's, share the root's one limit, and the one no running
server holds goes, least recently used first, when the other needs its room. A
server counts the caches nobody holds each time it measures, so another
server's cache counts as soon as that server stops. Servers running at once on
one root each keep to their own limit: none counts or removes a cache another
holds. A cache nobody holds when a running server removes it may be
the one another server is starting to open; that start then begins cold.
Every start, with `--persistent-cache` or without it, removes the namespaces
under its root (`--cache-dir`, which needs `--persistent-cache`, else the
default) that nobody used for 14 days, so a cache left behind in the default
root when the persistent cache is turned off goes too; one under another
`--cache-dir` goes at the next start that names that root. Only a directory
named as a namespace, 32 hex digits, counts as a cache: nothing else under the
root is touched.

The restore points the SSD cache copies ahead ([SSD cache](#ssd-cache)) are
what the next start takes back. The persistent cache copies them whether
memory has run short or not, and while their requests still run too, so that a
start after a crash takes them back. A point falls due when it is 2,048 tokens
deeper than the conversation's last point a restart would take back or being
written, at once however quick the turns, and its copy goes on though the
conversation does. The 2,048-token interval applies only to write-behind
copies of ordinary restore points. A disposable prefill checkpoint can go
straight to disk if it cannot get a slot in memory. After cancellation, a
later request that shares the prefix can resume from a checkpoint still in
the cache.

A crash loses what lies past the last point whose copy
landed: at most 2,048 tokens and a turn while nothing waits, up to twice that
while a copy is written, and more while copies wait for the write budget or
for reads and writes memory needs first. A conversation whose request runs at
the memory limit may give up its last landed point for the request's own pages:
until its next point lands, which is due at once, a crash loses that
conversation. The newest point short of a stride
waits for a clean stop (up to 6 s): where 1.7.3 copied an idle conversation's
newest point after 10 s, a crash after a pause now loses up to 2,048 tokens.
A full quota ranks what it holds by what giving it up loses, as the
[SSD cache](#ssd-cache) does: copies no state in memory or on the SSD needs
lose nothing and go first, then history and the copies of what memory still
holds (a conversation's points while it is in memory, which cost a write when
memory lets them go or a crash comes) together, the least recently used first,
and the only copies of a prefix memory no longer holds, which cost a hit, last. A
write takes room only from what is worth less than what it writes. A point's
copies, being copies of what memory holds, take room only from copies no state
needs, from history, and then from conversations that are not live: the
conversation unused longest that memory has let go, once that is six hours,
and the newest point of the conversation used longest ago, with every copy
only it needed,
once as many conversations as `--max-concurrent-requests` allows at once
were used after it. The head those conversations share stays while any of
them keeps a point, so the next conversation resumes at it. A loop whose
every iteration is a new conversation so keeps its newest conversations on
the SSD, where finished ones used to fill the quota and every new point was
refused. Between live conversations the earlier rule stands: under a full
quota with nothing idle left a conversation's newer point is refused
(`write_behind.refused`) rather than take another live conversation's
point, which that conversation's next point would write again whole, and so
on in turn (on Inkling-2-Mini at a 7G quota, 168-359 GB in 23 minutes before
that rule); as the live ones are no more than the requests that run at once,
none of them has that many used after it. A point's chain is copied before its state, so a refused point
leaves no state copy, only copies its next attempt goes on from, and an
attempt that finds no room writes nothing: with nobody new arriving, a full
quota writes nothing. Memory letting pages go writes them as before, taking
the room of history and of copies of what memory holds, those of the
conversation used longest ago first.

What a crash takes back depends on which of three states the cache is in:

- While the quota has room, every conversation's newest point within a stride
  is on the SSD, and the crash bound above holds.
- Once the quota is full, a new point takes the room of the conversation unused
  longest that memory has let go, or of one used before as many others as run
  at once, and the crash bound still holds for the conversations memory has.
  Where neither is left, as while the quota holds only conversations in use,
  new points are refused: each conversation keeps the last point it had copied, or
  none, and a crash loses everything past it, more than a stride, up to the
  whole conversation. The log says so when a copy ahead first finds no room, and
  again each time one does after another found room. What a restart takes back
  counts as unused for six hours until a request uses it, as nothing records
  when it last was, and goes in the order it was last used, or after a crash in
  the order its points were written.
- Once memory has let go more than the quota holds, the SSD holds what memory
  let go, which this process reads back as hits, and a crash may take back
  nothing: each demotion takes the room of the copies of the conversation used
  longest ago, and once those are gone the next conversation's, so the points
  break one after another. On the M6 b3 run
  (Inkling-2-Mini, a 2.5 GB quota) memory wrote 3.5 times the quota in its
  last six minutes and the restart took back no point.

Room comes back as history and copies no state needs go (a conversation's older
points once its newer one lands, a conversation that memory let go and a
request went on from); a refused conversation's next point is then copied,
writing only what its chain does not already hold. `/status` tells the three
states apart: `disk.used_bytes` below `disk.limit_bytes` is the first;
`disk.used_bytes` at the limit with `write_behind.refused` rising is the second;
`disk.kv_demotions` growing as well, past what the quota holds since it filled,
is the third. A larger `--max-cache-disk` cures the second and the third. A point
larger than what the cache may hold now,
its quota or what the volume leaves it, is not written. A request that computes
blocks of a point's chain again leaves their copies to the point: they count as
its copies, not as the request's KV. One whose KV spills writes its own over
them before its pages spill.

A start takes back every recorded point whose chain is whole; the
conversations the last process finished give their room to new points as any
idle conversation does. A clean stop
writes the waiting points (newest first, up to 6 s; while the write budget is
spent none, and the log says how many it left), gives up the copies no point
needs (up to 2 s), such as those of the blocks a long request wrote past its
point and the window parts no point's tail holds, and syncs the files. The
next start leaves behind, and frees, only what no recorded point holds: the
copies under a state only memory held, a point refused at a full quota among
them, and what the stop's deadlines cut short, the chain of a point whose state
it did not reach and copies no point needs past 2 s. After a crash of the server or its engine the next
start takes back what reached the disk; as the files are synced to the drive
only at a clean stop, a power loss or a kernel panic can also lose what macOS
had not yet written to it. Each state comes back with the class it had last: a checkpoint a request went on
to reuse as an ordinary state comes back as one; the copies no point needs
stay behind, and that start frees them. Every start serves its first minute on
probation: after two starts in a row fail within it, or one whose engine
reports its own failure, the next start begins empty. `/status` reports all
this under `disk` (`persistent`, `taken_back`).

### KV on the SSD

Qwen3.8-Flash-Next and Qwen4-35B-A3B attend only the blocks their index selects
([sparse attention](internals.md#sparse-attention)), so the KV of a long request can stay
on the SSD cache while memory keeps each page's index and the blocks decode
steps read. No option turns this on: it needs only the
[SSD cache](#ssd-cache), and with `--max-cache-disk 0` the target's context is
what memory holds, as a dense target's is.

- Each attempt to start a request decides it; a resume keeps it. A request
  whose KV, its prompt and `min(max_tokens, 4096)` tokens of output, is 2,048
  tokens or fewer, or takes no more in memory than spilling it would at its
  peak, keeps its KV in memory, and so does one whose KV, beside what the
  requests in service are projected to grow into, fits the memory free now
  with what a start may take (the cached prefixes nothing in use holds, the
  caches the model rebuilds and the memory spilling requests of its priority
  or a lower one give back, below, never the pages of a prefix it reuses nor
  the [expert store](#streamed-experts)'s chunks), counted in whole extents with
  the states its prefill holds, unless its images cannot fit beside its
  prompt's KV in what the memory plan holds one request ([memory and
  context](#memory-and-context)); any other spills. A request whose KV fits
  in the pages a spilling request keeps whole anyway keeps its KV in memory.
  So does one that cannot spill, the SSD cache closed or its quota short,
  where it fits the context memory holds of one request, its prompt's KV fits
  there beside its images, if any, and memory holds its KV now: beside other
  requests in service, with what a start may take, as
  above; alone, with what a request in service may take, the buffers the
  next request starts from among it. Where memory does not hold it, it waits
  for the other requests in service, and makes one of a lower priority yield
  only while all of them are of a lower priority. Alone, where memory holds
  its prompt,
  it keeps its KV in memory with its output bounded to what memory holds, as
  the SSD cache bounds a spilling request's, and ends at that bound; where
  memory does not, it takes the SSD cache's bound on its output or waits for
  its quota as a spilling request does, and is otherwise refused at its
  start rather than fail partway through its prefill. The refusal names what
  the SSD cache has for it and, as `capacity_exhausted` does, the request's
  lane and tokens and `device_untracked_bytes`, with the memory its prompt
  needs (`memory_needed_bytes`) and what memory has for it
  (`memory_available_bytes`).
- A request in memory whose KV cannot grow, in decode or in prefill, spills
  from then on rather than yield its lane or fail, where that covers what it
  lacks: what spilling the pages only it holds frees, past its first 2,048
  tokens and its last 64 pages, less the hot block cache's floor its
  decode's reads need (585 MiB), which takes a request of about 62K tokens
  or more. Its pages whose copies have landed, as a prefix restored from the
  SSD cache or copied ahead has them, give back the memory it lacks at once,
  as below, so it misses no step; it waits only while the copies it starts
  land, its growth then giving back the memory of those it lacks, and a
  prompt prefilling beside it waits for those up to the time of one of its
  units (`--decode-share`).
  From then on it is a spilling request like any other, a prefill going on
  as one's.
  No other request and no shortage of the host's makes a request spill.
  When other memory is short,
  a state, a spilling request's reads, or the host's, what can go goes in a
  fixed order: a cached prefix, the caches the model rebuilds, the pages of
  spilling requests (below; for the host only under macOS's warning or
  critical pressure),
  then, for a request in service, a chunk of the store above its floor, of
  which a target that can spill has none.
- A spilling request writes each committed page once to the SSD cache and
  keeps the page in memory while memory lasts: it decodes on its pages in
  memory and reads nothing back. Once memory is short, a page whose copy has
  landed gives its memory back, the oldest first, and keeps only its index,
  24 KiB of the int8 page's 414 KiB: as much as a request lacks, in whole
  extents, for the request's own growth or reads, for a request in service or
  a start of its priority or a higher one, and under macOS's warning or
  critical pressure for the host, which takes every request's, the lowest
  priority's first. Where every request holding them
  reads pages back already, a request's growth, one the host refuses among
  them, first takes the pages it lacks in place. Where those would leave too
  few index pages free for the next, an extent more gives its memory back
  with them and refills them; without that extent pages give back nothing in
  place, since the memory left may hold no new index pages. A prefix's page
  that several requests share gives its memory back only where the one
  asking may take it from each of them, and beside it the memory each of
  them then needs for its reads, and never while a request that starts with
  its KV in memory restores it; it does so once, and counts once in what a
  start may take. A request's reads then miss only the blocks of the pages
  given back. Alone at the memory wall, a spilling request waits while its
  writes land rather than fail. Its first 2,048 tokens, which rows with less
  history read whole, its last 64 pages and the pages still being written
  stay whole. The memory a page gives back leaves with the extents it empties
  and pays for the index pages it moves into, so pages keep giving memory
  back under critical pressure too. With `--kv-spill always`, for
  validation, each page keeps only its index as soon as its copy lands.
- A decode step reads, after each attention layer selects its blocks, the
  selected blocks not in memory into one hot block cache that all requests
  share, a page's in one read from its first missed block to its last on the
  32 SSD readers, and attends them there.
  The cache holds at least, for n decoding requests, the blocks each
  request's 16 rows select and 8 rows' more, 12,288 blocks a layer (585 MiB)
  for one, taken
  whole as a request some of whose pages gave their memory back starts decoding,
  by the same release as its first pages give memory back, whichever request's
  claim it was for; its target is, under auto, the readers' memory the history
  staging below sets aside, up to the most its lanes' floors take, as it holds
  nothing from the stores there, and `--sparse-kv-memory` sets it; toward it it
  grows only while a request holds a floor. A decoding request's floor goes only
  with the request. While no request reads above the floor, the cache's memory,
  up to 1,755 MiB after the last spilling request ends, is among the first to go
  when memory is short, as a cache the model rebuilds. It shares the readers'
  memory with the history staging below, which the plan sets aside the larger
  of, so a target within the staging takes nothing from the expert store.
- A prefill streams each attention layer's history from the SSD cache into
  staging, a layer's pages read whole (36 KiB each) while the previous layer
  runs. A second buffer, which lets the next layer's reads overlap this
  layer's attention, is planned where the readers' memory holds it already,
  or where what the streamed stores and the first 64K tokens of KV leave
  holds it: where a store binds that is nothing, and the store keeps the
  room; otherwise the buffer takes it from the KV kept resident beyond them.
  A request reads nothing back, and takes neither the staging nor the hot
  block cache, until its first pages give memory back.
  A prefill whose history is on the SSD runs alone, and with others waiting
  it takes the fewest rows whose work covers its reads. The staging holds
  nothing between prompts: a decoding request's floor of the hot block cache
  takes its place, and the next prompt that streams allocates it again.
- The next turn finds its pages' index in memory, or reads it back, and
  continues without prefilling the conversation again; with
  `--persistent-cache`, after a restart too.
- The `--max-cache-disk` quota holds spilled KV beside the cached copies.
  Spilled KV of requests in service may take all of the room its volume has
  beyond the floor, while `auto` keeps cached copies to a quarter of it: a
  request of 1,010,000 tokens takes 13.5 GB of slots, about 24 GiB free with
  the floor.
  A spilling request commits slots for its KV when admitted; one the cache
  cannot hold even alone is refused, one that other requests' commitments
  keep out waits, and one whose prompt fits but not its output ends at the
  bound it was admitted with, which Messages reports as
  `model_context_window_exceeded`. A request that cannot spill, the cache
  short of room, its file closed or its write budget spent, keeps its KV in
  memory where it fits the context memory holds of one request
  (`context_bounds.resident`), its prompt's KV fits there beside its images,
  if any, and memory holds it now, or alone its prompt under memory's bound
  (above). Past what it committed, as when its output
  outgrows the 4,096 tokens admission counted, a request commits each
  page's slot as it writes it, while the room lasts; its pages stay in
  memory beyond it, and the other requests' committed pages are still
  written.
- The KV a spilling request writes is in use and always written, so one long
  request may overdraw `--max-cache-disk-writes` once. Until the budget
  covers what spilling requests were promised, a new request that would
  spill keeps its KV in memory where it fits the context memory holds of
  one request and memory holds it now, or alone its prompt under memory's
  bound (above), waits for the other requests in service where memory does
  not hold it beside them, and is refused otherwise (`kv_write_budget`, 503
  with a `Retry-After` of the seconds until the budget covers them again as
  it refills).
- A block that cannot be read back fails only the requests that read it, as
  `kv_unreadable`, which they may retry; the copy is dropped.

A request's outputs are the same whether its KV spills or not, bit for bit,
for the same schedule and cache hits. `/status` reports the plan's floors
under `memory_plan.budget.kv_spill` and what spilling does under `kv_spill`
([status](api.md#status-readiness-and-metrics)). Startup logs one line: the context
and what bounds it, the KV a request may keep in memory, the hot cache and
its floor, the staging buffers and the room the SSD cache has for active KV;
or why long requests keep their KV in memory.

## Model storage

Allow space for the target and BF16 draft downloads: up to about 21 GB for the
Qwen3.8-27B 4-bit examples, 24 GB for Qwen3.6-35B-A3B, and 37 GB for
`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, the desktop app's recommended model
from 24 GB, its 11.5 GB PLE table, vision projector and draft included. Other
variants have different sizes. Downloads use the Hugging Face cache, and
`brew upgrade splash` keeps the installed models. Splash keeps no other copy of
the weights on disk.
Agents keep their sessions in their own homes
([files Splash writes](#files-splash-writes)).

### Revisions

Each start follows the model's default branch, or the branch or tag
`--revision` names: one Hub request of at most 5 seconds asks for its current
commit, and when the Hub answered, another asks for the commit of the draft
repository's default branch, or of the branch or tag `--draft-revision` names
([Drafts](models.md#drafts)). A new commit downloads only
the files that changed, and of a GGUF or safetensors file the earlier commit's
copy holds, only the tensors that changed: the rest is taken from that copy, and
the file is kept only once its SHA-256 is the one the Hub lists, else it
downloads whole. It replaces the installed model once it is installed,
freeing the earlier commit's files, unless another tool's files share its
snapshot. An older `--revision` downloads them again, as a new commit that then
fails to load would need. There is no update flag; to stay on one commit,
pass it as `--revision`. A 40-hex `--revision` never moves and keeps the draft
installed with it, though its first installation, online, takes the draft
repository's default branch as it stands then; `--offline` (or
`HF_HUB_OFFLINE=1`) forbids the Hub. Both start an installed model without a
request. The one exception is a text-only installation of a family that serves
images, as Inkling-2-Mini's from 1.7.2: under a 40-hex `--revision` its start
asks the Hub for that commit's listing, to take its tower in, until it has the
tower or the listing has none Splash serves ([Vision](models.md#vision)).
A 40-hex `--draft-revision` pins the draft as a 40-hex `--revision` pins the
target: its first installation takes that commit, and no start asks for the
draft again. Without `--draft-model`, the commit may be one of a draft the
family named before, as RadixArk's for Qwen4-35B-A3B until 1.8.0
([Drafts](models.md#drafts)). Each `--draft-revision` is an installation of
its own, beside the model's without one; it cannot be combined with
`--model-dir` or a local `--draft-model` directory, which name files, not a
repository's commits.

When the Hub does not answer, or a new commit cannot be installed, the
installed model starts, with a line naming the reason. Without the Hub, Splash
rebuilds a missing or damaged installation from the files it downloaded
before, for the same revision. It pins the commits it installs in the Hugging
Face cache (`refs/splash`), so pruning the cache keeps an installed model's
files, and records there the commit of a default branch, as `hf download`
does (`refs/main`). Without the Hub, a new installation of a default branch
takes that commit; where its snapshot lacks the GGUF a `:VARIANT` names or
its projector, as one an interrupted download of the branch's next commit
left holds only the files it fetched, it takes the newest cached snapshot that
holds them all and names that commit, and with none it says which commits it
looked at. [Installation](internals.md#installation) gives the mechanics.

### Model cache

To download new models to another disk, set the cache location before serving:

```sh
HF_HUB_CACHE=/Volumes/Models/huggingface splash serve --model mlx-community/Qwen3.8-27B-4bit
```

`HF_HUB_CACHE` selects the Hugging Face download cache. Alternatively, set
`HF_HOME` to relocate the Hugging Face home directory, including its default
`hub` cache. Model links stay in Splash's data directory; existing downloads
are not moved, and an installed model keeps reading its files where they are,
also when a new draft has Splash assemble it again.

### Files Splash writes

| Path | Holds |
| --- | --- |
| `~/Library/Application Support/Splash` | The data directory of a packaged install: `models/`, the installed models' links into the Hugging Face cache and the metadata derived from GGUFs; `runtime/`, the locks and [serve records](#serve-record) of running servers; and `thinking.key`, which encrypts the Messages reasoning a response hides. A source checkout keeps the first two in `install/models` and `build/runtime`. `pin-owners/` records whose each of Splash's pins in the Hugging Face cache is, a checkout's and every data directory's too, so that deleting or updating a model frees the files only the pins of a checkout or data directory deleted since kept. Deleting or updating a model keeps the Hugging Face cache files that a model of another data directory or checkout of this account links, with or without a pin, and frees none while one of those cannot be read, as on a disk that is not mounted: after a deletion the app then says that its files stayed ([installation](internals.md#installation)). `SPLASH_DATA_DIR` names another directory for `models/` and `thinking.key`, of a checkout too; `runtime/` and `pin-owners/` stay where they are. |
| Hugging Face cache (`HF_HUB_CACHE`, by default `~/.cache/huggingface/hub`) | Model and draft downloads, with Splash's pins under `refs/splash` and the commit of a default branch as `refs/main` ([revisions](#revisions)). |
| `~/Library/Caches/Splash/prefix-cache` (`--cache-dir`) | The [persistent cache](#persistent-cache), with `--persistent-cache` only, within the [SSD cache](#ssd-cache)'s limit. Every start removes the caches there that nobody used for 14 days. |
| `$TMPDIR/splash-cache-*` | The [SSD cache](#ssd-cache)'s files, on by default, without `--persistent-cache`, or when another process holds the persistent cache's directory or it cannot be used: one of KV pages and one of states, together at most about the SSD cache's limit: under `auto` a quarter of the volume's free space beyond its floor, up to 32 GiB, or the size `--max-cache-disk` sets while the volume keeps its floor. Each is unlinked as it is created, so no directory lists it and macOS's storage settings count it as System Data, and its space returns when the engine exits, even after a crash. `--cache-dir` does not move them; they follow `TMPDIR`. |
| `~/Library/Logs/Splash/crash` | [Crash traces](internals.md#failures-and-crash-traces), with `SPLASH_CRASH_TRACE=1` only. |
| Pi's `models.json` (`~/.pi/agent`, or `PI_CODING_AGENT_DIR`) and the Hermes profile (`~/.hermes/profiles/splash`, or `splash-<port>`) | The settings `splash pi` and `splash hermes` write ([agent launchers](#agent-launchers)). Every agent keeps its sessions in its own home; `splash claude`, `codex` and `opencode` pass their settings at launch and write none. |

`SPLASH_DATA_DIR` keeps the models and the thinking key apart, as for a second
installation beside the first: an absolute path, `~` and `~USER` expanded,
which every `splash` command, the server, shell completion and the
[desktop app](package.md#desktop-app) read. A relative one would move with each
program's working directory: every command and the app refuse it, and
completion offers no installed model. The locks and serve records stay in
`runtime/` whatever it names, so that it divides none: a second server on a
port still finds Splash serving there, the
[tester installer](package.md#private-test-releases) still sees every server,
and a checkout's builds still wait for one another.

## API model aliases

Repeat `--served-model-name NAME` to accept additional API model IDs. The full
`--model` ID still selects the model. By default `/v1/models` lists that ID
first, followed by unique aliases; each alias's `root` identifies the loaded
model, and generation and scoring responses report the real model ID even when
requested through an alias. The model list and lookup support both names.

Some clients check a response's `model` against the name they requested and
reject the real ID. For them, add `--announce-served-name`, which requires
`--served-model-name`: responses then report the first alias, whichever
accepted name the request used, and `/v1/models` lists that alias first and
gives every other entry, the real ID included, that alias as its `root`, so
`splash <client>` configures clients with it. `/status` keeps reporting the
loaded model.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --served-model-name local-qwen
```

Aliases cannot contain whitespace, control characters, `\`, `%`, `?`, `#`,
or empty, `.` or `..` path segments. This keeps model discovery URLs unambiguous.

## Default reasoning effort

`--default-reasoning-effort` (or `SPLASH_DEFAULT_REASONING_EFFORT`) sets the
fallback for Chat `reasoning_effort` and Responses `reasoning.effort` when absent
or null. Accepted values: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`,
`max`; `off` is the same as `none`, as Qwen4's template names it. An
explicit request value wins; the CLI flag takes precedence over the
environment. Unset, the model's template default is unchanged. An effort, the
default or a request's own, reaches the template as `enable_thinking`, false
for `none`, and as `reasoning_effort`, not as a token budget, so a template that
switches reasoning by either follows it. A template that rejects an effort
renders an alias: `high` for `medium`, `xhigh` for `high` and `max`, `low` for
`minimal`; one that rejects `none` renders by `enable_thinking` alone while
thinking is off, and one that reads no `enable_thinking` either, which has
nothing that turns thinking off, renders the least effort it takes, the first
of `minimal`, `low`, `medium`, `high`, `xhigh` and `max` it renders, which is
then `none`'s alias. Qwen4's templates take `xhigh`, `high`, `low` and `off` alone,
so on Qwen4 `medium` renders as `high`, `max` as `xhigh`, `minimal` as `low`
and `none` as `off`. The server logs the first request of each effort served
as its alias, as
`Reasoning effort · medium is served as high: the chat template of <model> rejects medium`,
and `/status` lists each such effort with its alias as
`reasoning_effort_aliases` (`{"medium": "high"}`). A
template that cannot give the thinking a request asks for, one that always or
never thinks, renders as it can, and the request reasons as its prompt does. A
template that refuses a request's messages returns 400 with its reason.

Flint's template has no thinking switch: its generation prompt is
`<|assistant|>` alone, whatever the effort or `enable_thinking`, and the model
decides each turn whether to reason. Both reach its template and change
nothing; a reply whose output opens with `<think>` returns that block as its
reasoning, and any other reply is all answer
([chat formats](models.md#chat-formats)).

Inkling 2's template tells the model the effort, `Thinking effort level: 0.9`
unless the request names one, `0` for `none` and `enable_thinking: false`, and
appends no generation prompt: the model opens its reasoning itself and decides
how long it reasons, and at `none` it still reasons, briefly. Its effort
reaches the model, so `/v1/models` lists its efforts and `--reasoning-effort`
and `--default-reasoning-effort` set them, but turns nothing on or off:
`/status` reports `reasoning_switch` `false`, as for Flint, and a client must
leave room for the reasoning in a request's output limit, which a [thinking
budget](#thinking-token-budget) caps at every effort.

Muse Glimmer's template tells the model the effort too, in the system message
it always writes, as a reasoning strength: `Reasoning strength: 8.`, `32.`,
`256.` or `512.` for `low`, `medium`, `high` and `xhigh`, `512.` unless the
request names one; `minimal` is served as `low` and `max` as `xhigh`. Its model
opens its reasoning itself, a message to `self`, and nothing in the template
turns it off: a request of `none` or `enable_thinking: false` is told its least
effort, `low` (in `reasoning_effort_aliases`, and once in the log for each way
such a request is served, as `Reasoning effort · none renders as low, as the
chat template of <model> rejects none: a request at none writes no reasoning,
as no call may start`). Such a request, or one of a [thinking
budget](#thinking-token-budget) of 0 at any effort, has its reasoning turned
off as follows. Where no call may start (no tools, or `tool_choice` `none`),
the model writes no reasoning: its generation prompt goes on to the answer's
opening, `<|start|>assistant to=user<|message|>`, unless a grammar the request
asks for (a response schema's, `tool_choice` `none`'s) holds its turn, which
then holds no message to `self`. Where a call may start, the model decides on
it as it reasons: under a budget other than 0 it reasons all the same, and no
grammar holds its turn but one the request asks for, which then lets it reason;
under a budget of 0 a grammar of its calls and its answer, with no message to
`self`, holds its turn whatever the request asks for, so that `ignore_eos` is
refused beside it ([chat formats](models.md#chat-formats)). Either way the
response holds none of the reasoning, no `reasoning_content`, `thinking` block
or `reasoning` item, and no stop string is searched for in it, while the usage
counts its tokens. The app's chat title request (effort `none`, a budget of 0,
32 tokens) gave a title 12 times of 12 at temperatures 0 and 0.2. With a
weather tool, the model called it for 5 weather questions of 5 in Messages
without `thinking`, in Chat at effort `none`, with `enable_thinking: false` and
under `--reasoning-effort none`, reasoning 7 to 13 tokens each that no response
held; under `tool_choice` `none` at effort `none` it answered the 5 in text
without reasoning, and under a budget of 0, whose grammar lets a call start, it
answered the 5 in text, well-formed, with 0 reasoning tokens. `/v1/models`
lists its four efforts, `xhigh` the default, with `thinks` true;
`--reasoning-effort` and `--default-reasoning-effort` set them; and `/status`
reports `reasoning_switch` `false`, as for Inkling 2, the template's effort
switching nothing.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --default-reasoning-effort none
```

`--reasoning-effort` (or `SPLASH_REASONING_EFFORT`) sets the effort of every
request instead, with the same values: each Chat, Responses and Messages
request, `/apply-template` and token count renders as though it had sent that
effort and nothing else of reasoning. The effort replaces the request's
`reasoning_effort` or `reasoning.effort`, the effort of its Messages `thinking`
and `output_config`, and an `enable_thinking` or `reasoning_effort` among its
`chat_template_kwargs`; `none` turns thinking off for every request. It is for
a server whose clients ask for thinking themselves: a Messages request's
`thinking` outranks the default effort, so a coding agent that sends one on
every turn thinks on every turn, whatever the default. A malformed field is
refused with the 400 it gets without the option.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --reasoning-effort none
```

It leaves no request for a default effort to set, so the server refuses it
together with `--default-reasoning-effort`, from either's flag or environment
variable. A [thinking token budget](#thinking-token-budget), the server's or a
request's own, still caps the thinking of a request that thinks: the effort
says whether and how hard a request thinks, the budget for how long. A model
that decides itself whether to reason takes no effort, so the server refuses to
start one, such as Flint, with the option; Inkling 2's and Muse Glimmer's
models take the effort their templates tell them.

`/v1/models` reports, as `reasoning`, what efforts do to the model's default
template, rendered as at startup: `thinks`, whether a request without an effort
reasons; `efforts`, the efforts besides `none` that the template renders, and
differently, each named by the one of those rendering alike that no alias
stands in for (`low`, `medium` and `xhigh` for Qwen3.8; `low`, `high` and
`xhigh` for Qwen4; none for Qwen3.6, whose template switches reasoning on and
off alike at every effort); and `default`, the one of them a request without
an effort renders like, `--default-reasoning-effort` in place of the
template's (`xhigh` for `high` on Qwen3.8; `high` on Qwen4). Where a request's effort decides nothing, `thinks` is `null` and
`efforts` empty, so that a client offers none: for Flint, whose model decides,
and under `--reasoning-effort`, where the server does, and `/status` names its
effort as `reasoning_effort`.

`/apply-template` uses the same default. Anthropic `thinking` keeps its protocol
semantics (off when omitted) unless the request's `chat_template_kwargs` set
`enable_thinking`; judgment endpoints always disable thinking. The
built-in chat page offers Auto, the efforts `/v1/models` reports and Off, and
no menu where `thinks` is `null`; it sends no effort unless the user picks one.

The console's Started line names the request the engine took, by the id its
Done, Cancelled or Error line names too, says where its reuse of the cache
ended and why (`reuse ended: nothing matched`, `prompt parts from the cache at
N`, `KV matched N tokens past the last state`, `an SSD read to N failed`; the
request's `reuse_end` in its usage), and shows how each chat request
reasons: the effort it sent, or `absent`; after an arrow, the effort it
rendered with where the server gave it another, the default or the one
`--reasoning-effort` sets; the effort its `chat_template_kwargs` set, which
the template renders over the others, followed by `(chat_template_kwargs)`;
its `enable_thinking` when it set one that counted; and whether it thinks, as in
`Started · request 12 · input 2,473 · cached 0 · reuse ended: nothing matched · effort absent → low · thinking on`,
`effort low (chat_template_kwargs) · thinking on`
or, under `--reasoning-effort none`, `effort high → none · thinking off`. A
model that opens its own reasoning, as Inkling 2 and Flint do, decides whether
it thinks, and the line names the effort alone. A run whose engine failed
before its first token ends with a line
`Retry · request N · after the engine restart`, and the restarted engine's run
of the request has lines of its own, under another id
([engine restarts](#engine-restarts-and-sleep)); a request whose re-run never
runs ends with a line under the failed run's id: Error where it is refused or
ended while it waits, and Cancelled where its client leaves.

A Chat or Messages request's `chat_template_kwargs` are passed to the template
as variables and outrank the effort, and in Messages `thinking`, so
`{"enable_thinking": false}` turns reasoning off and reaches the template as
`reasoning_effort` `none` too, as effort `none` does, and `true` turns it on,
at the template's default effort where the effort is `none`. `enable_thinking`
must be a boolean; null leaves it to the effort. Chat also takes it at the top
level, with the same effect; sent both ways, the two
values must agree. They cannot set what Splash
passes itself, such as `tools` or `add_generation_prompt`.

## Thinking token budget

A reasoning model can spend its whole output limit thinking and return no
answer. A thinking token budget caps the thinking: once a request has selected
that many tokens in its thinking block, the engine selects the thinking end,
which closes the block with `</think>`, and the model answers within the output
limit that remains. Its `reasoning_tokens` then equal the budget plus the end's
tokens before `</think>`. Where a grammar constrains the output, as for
structured output and in the cases [tool calls](api.md#tool-calls) lists, thinking can
end only between whole characters: where the budget's last token holds part of
a character, as a byte of a rare Chinese character or of an emoji can, the
request thinks on until the character is complete, a token or a few, and its
`reasoning_tokens` count those tokens too.

- Chat Completions and Responses take `thinking_token_budget`, a non-negative
  integer; `-1` sets no cap, and an absent or null value takes the server's.
- Messages caps `{"type": "enabled"}` thinking at its required `budget_tokens`,
  an integer of at least 1024, as in Anthropic's API; one at or above
  `max_tokens`, which Anthropic's API allows with interleaved thinking, sets no
  cap. Adaptive thinking takes the server's budget.
- `--thinking-token-budget N` (or `SPLASH_THINKING_TOKEN_BUDGET`) is the
  server's budget; unset, thinking has no cap.
- `--thinking-end-text TEXT` (or `SPLASH_THINKING_END_TEXT`) is the server's
  thinking end: text without the template's special tokens, then `</think>` as
  its own token, at most 64 tokens in all. For Inkling 2 and Muse Glimmer,
  whose `<|end_message|>` and `<|eom|>` close their thinking, the `</think>`
  stands for that close, so that one text ends every model's thinking, as the
  app passes it to each.
  The server checks the text with the model's tokenizer when it starts, and
  stops with an error on one that breaks these rules; an Inkling 2, Flint or
  Muse Glimmer model the app starts leaves such a text out instead, with a
  warning line,
  and ends its thinking at its close, as the app passes its one text to every
  model. Unset, the end is the close the chat template writes after a
  reasoning, which the server probes at startup: a line break then `</think>`
  for Qwen's templates, `</think>` alone for Flint's; Muse Glimmer's writes no
  `</think>`, and its close, `<|eom|>`, alone ends its thinking. The next
  request then
  renders the close of a reply whose thinking the budget ended as the tokens
  the budget selected, so that its prompt keeps to the reply's tokens through
  the cut and can read the reply's cached KV past it; an end that closes
  otherwise, such as `</think>` alone on Qwen's templates, departs from the
  reply at its close. Where the cut follows a space or a line break, the prompt
  still departs there: Qwen's templates trim them from the reasoning.

A model whose thinking is cut mid-thought may go on planning in its answer, and
may close that with a `</think>` of its own. A chat answer drops every `</think>`
token after the reasoning's end, the budget's or the model's own, and with
thinking off: only the tag goes, the newlines around it stay, and a tool call's
arguments and a structured answer's JSON keep theirs. A `</think>` the model
spells in text, as an answer that quotes it does, stays. A text completion keeps
its text as written. An end text that turns to the answer first helps it answer
at once,
such as this one adapted from the sentence Qwen suggests for its models: a blank
line sets it apart from the cut thought, and the model writes the one after
`</think>` itself.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --thinking-token-budget 12000 \
  --thinking-end-text $'\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>'
```

A budget applies where generation starts in a thinking block, and where the
model opens its thinking itself, as Flint (`<think>`), Inkling 2
(`<|content_thinking|>`, after `<|message_model|>`) and Muse Glimmer (a
message's header, `<|start|>assistant to=self<|message|>`) do. Flint reasons
only where its output begins, and the budget caps that block. Inkling 2 and
Muse Glimmer may reason again after text, and the budget counts the thinking of
every block they open together, a block the model closes itself leaving the
tokens it did not spend to the next. Every message of Muse Glimmer's opens with
`<|start|>assistant to=`, its recipient and `<|message|>`, so a block opens
only where the prompt's tokens and then the output's come to end with that
whole header, which the generation prompt begins, and once the budget has run
out the engine never selects the recipient `=self`, one token, after
`<|start|>assistant to`: the model writes its next message to another, as its
answer, its commentary or a call. A request of a budget of 0 writes no
reasoning: it starts in its answer, or under a grammar that holds no message to
`self`, its own or, where it may call a tool, one of its calls and its answer
([default reasoning effort](#default-reasoning-effort)), and the response holds
no reasoning. On the model, budgets of 16 and 32 reasoned exactly that many
tokens and answered, 20 requests of 20. Once the budget has run out, the engine
ends the open block and the model opens no other, none at all under a budget of
0, so that it answers or calls a tool next. Its opening's tokens count toward
the output limit, and a budget the output limit reaches first changes nothing;
the output limit can also cut the end short. Where the context leaves a request
less room than its output limit, the budget keeps its share of that room, and
the answer the rest, a limit past the budget plus the room counting as the
budget plus the room: a budget of 24,576 under a limit of 32,768 with 20,000
tokens of context left ends thinking at 15,000, and one of 8,192 under a limit
of 2,147,483,647 with 122,072 left at 7,676. The family's option report
(`install/families.py`), which the app reads, offers `--thinking-token-budget`
and `--thinking-end-text` to a family whose prompt or model opens the
reasoning. Where the output may call a tool, a call's opening ends thinking
too, so the end never lands inside a call: the engine takes any `<tool_call>`
token for that opening. The reply's reasoning can go on past it, after a stray
`<tool_call>` that no `\n<function=` follows and after a call the model opens
before its `</think>` ([tool calls](api.md#tool-calls)), and the request's
`reasoning_tokens` can then exceed the budget. Only the end is forced, and a
close the model selects itself before the budget ends the count. Text
completions have no reasoning split and refuse a budget with 400.

## Strict thinking

Qwen4-35B-A3B and Qwen3.8-Flash-Next sometimes select `<|endoftext|>` inside
an open thinking block, more often deep in a long one, which ends the request
there: the reply is reasoning alone, with `finish_reason` `stop`, no content and
no tool call, and an agent takes its turn for finished. A chat request strict
thinking holds, one that starts in a thinking block, selects no stop token
until its thinking closes, at `</think>` or, where the output may call a tool,
at a call's opening: in its place it selects the token the model ranks or draws
next, so the model goes on thinking and closes the block itself.
`--strict-thinking` (or `SPLASH_STRICT_THINKING`) says which requests it holds:

- `off` (`0` or `false` in the variable), the default: none, so every
  request ends as the model ends it.
- `auto`: only those that offer tools, as an agent's turns do: tools offered
  under a `tool_choice` other than `none`, in Chat, Responses and Messages
  alike. A request without tools ends as the model ends it.
- `on`, the flag alone (`1` or `true`): every one.

Output under a grammar (a required or named tool, `parallel_tool_calls` false,
a strict tool, a response format, `tool_choice` `none`) ends no thinking on a
stop token in any mode: its grammar admits none before the close ([tool
calls](api.md#tool-calls)). The rest of the output, and any request that starts
outside thinking or ignores its stop tokens, selects as without it, as does
every request of Inkling 2, Flint and Muse Glimmer, whose models open their own
reasoning. A
step of speculative decoding keeps no token past the close, whose next tokens
are selected again with the stop tokens. Pair it with an output limit or a
[thinking budget](#thinking-token-budget): thinking that would have stopped goes
on until it closes, up to the context's end for a client that sets no limit.
In the Mac app, open **Advanced → API Settings → Prevent early stop during
thinking**. Choose **Off** (the default), **When Tools Are Available**
(`auto`) or **Always** (`on`). A switch left on in an earlier version
maps to **Always**.

`/status` `strict_thinking` names the mode and counts, since the server
started, the `requests` it held, and, of every request in any mode, those the
output limit ended inside their thinking (`thinking_open_at_length`). A model
such as Inkling 2 can return to thinking after emitting text. The Done line
marks these two conditions independently with `strict thinking` and `thinking
open at length`. The server does not count suppressed stop tokens.

## Agent launchers

Agents must already be installed; `splash claude|opencode|codex|hermes|pi`
connects to the running server. Arguments pass through, for example
`splash codex resume --last` or `splash hermes chat -q "Hello"`. `splash`
reaches the server on loopback without a proxy, over TCP at
`http://127.0.0.1:PORT`, once it is ready. Where none answers there but a
Splash server holds the port, one that listens on another address or a UNIX
socket or still starts, the refusal names that server as a second `serve` on
the port does: its PID, model, port, `--host` and the phase of its [serve
record](#serve-record), as in
`(PID 4242, model ID, port 8000, host unix:/tmp/splash.sock, phase ready)`.
Of a server that listens on loopback and whose record says `ready`, the
refusal says only that it does not answer, as one that is stopping does not.
Where the environment names a proxy (`http_proxy`, `https_proxy` or
`all_proxy`, in either case), it adds
`127.0.0.1`, `localhost` and `::1` to the agent's `NO_PROXY` and `no_proxy`,
keeping the hosts already there and leaving `*` as it is, so no proxy receives
the server's key. A proxy set only in macOS system settings is left to that
setting's own exceptions.

`splash claude` starts Claude Code in its default permission mode, whatever the
user's settings say; `splash claude --permission-mode auto` selects auto mode.
Splash gives no verdict on a tool call, so the launcher sets
`CLAUDE_CODE_AUTO_MODE_SERVER=0`: Claude Code then reviews each action with
classifier requests of its own, which the served model answers like any other
(a prompt of about 30K tokens, prefilled once and cached; a request the client
gives up on keeps its prefill, and the one it sends again resumes there). Auto
mode works this way with Claude Code 2.1.278 and later, and with 2.1.236, which
asks no server; 2.1.269 and 2.1.277 ask on every request, read no such variable
and deny the calls.

`splash pi` adds a `splash` provider to Pi's `models.json` (`splash-<port>` for
a server on another port), preserving other providers, settings and sessions.
It rewrites the file as plain JSON, so it refuses one with the `//` comments or
trailing commas Pi accepts rather than drop them.
Where every chat template of the server renders a later system message in
place (`/status` `chat_template.later_system`, [tokenizer and chat
templates](models.md#tokenizer-and-chat-templates)), the provider's model says so to
Pi, which otherwise folds the system messages it adds as a session goes on
into the first: the prompt then keeps its start, and the server its cache.
The provider maps each reasoning effort `/v1/models` lists to itself, so Pi
offers `xhigh` and `max` where the server's template renders them.
The chat page names no model, and the launchers configure each client with the
model ID the running server reports, so a client need not list a model in its
own catalog for Splash to serve it under its full repository ID.
`splash opencode`, `pi` and `hermes` configure an output limit per response of
32K tokens (`CLIENT_RESPONSE_TOKENS` in `install/clients.py`); OpenCode and
Hermes, which reserve it out of the context they compact at, get a quarter of a
context under 128K instead. Hermes 2026.9.7 and later ignore it and, like Codex,
leave the limit to the server; Claude Code keeps its own, which
`CLAUDE_CODE_MAX_OUTPUT_TOKENS` raises.

`splash hermes` runs Hermes in the `splash` profile (`splash-<port>`) of the
user's Hermes root, `~/.hermes` or the root `HERMES_HOME` belongs to, and
creates it with `hermes profile create` on first use. It changes only the
profile's model settings, though its rewrite of the profile's `config.yaml`
drops any comments there; Hermes's tools and the root's `config.yaml` remain
the user's.

With `SPLASH_API_KEY` set, Pi's `models.json` and the Hermes profile name the
variable instead of holding the key: Pi and Hermes read the key from their
environment, so one started without `splash` needs the variable in its shell.
A file these launchers rewrite keeps its mode, and one they create is private;
through a symbolic link they rewrite the file the link names.

## Upgrading from earlier versions

Before 1.2.0, Splash gave Hermes a home of its own: `hermes` in
`~/Library/Application Support/Splash/runtime` in a release, or in a checkout's
`install/agents` (earlier `install/profiles` or `build/runtime`), and
`ports/<port>/hermes` there for a server on another port. Hermes took each home
for its root, except `install/profiles/hermes`, whose root was the checkout's
`install/`: a Hermes that manages its own runtime installed its tools in its
root and pointed the `hermes` command at them. An upgrade leaves these homes and
their sessions in place, and Splash no longer uses them. While one still exists,
run `hermes pm install` once in a normal shell; it installs Hermes's tools under
`~/.hermes/tools` and points the `hermes` and `hermes-acp` launchers in
`~/.hermes/hermes-agent/.hermes/bin` at them. Once those launchers name no old
root, or do not exist, as with Hermes before its managed runtime, delete the old
homes with the sessions Splash started there, and the files Hermes added to a
checkout's `install/`, which `git status` lists as untracked.

Splash 1.1 kept prepared copies of the weights in
`~/Library/Caches/Splash/weights` (or the directory `SPLASH_WEIGHT_CACHE`
named), which nothing reads now and which can be deleted. While the default
directory remains, the native runtime says so when it starts, with its size.
