# Server

## Build and run

```sh
git clone https://github.com/incoai/splash.git
cd splash
make -j4
./splash serve --model mlx-community/Qwen3.8-27B-4bit
```

`--model` names a Hugging Face repository. Splash tells the model from the
repository's own metadata and pairs the DFlash2 draft trained for it. It loads:

| Weights | Example |
| --- | --- |
| [MLX](models.md#mlx-targets) | `mlx-community/Qwen3.8-27B-4bit` |
| [GGUF](models.md#gguf-targets), `OWNER/REPO:VARIANT` | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` |
| NVFP4 of [Model Optimizer](models.md#model-optimizer-targets) or [compressed-tensors](models.md#compressed-tensors-targets) | `nvidia/Qwen3.8-27B-NVFP4`, `unsloth/Qwen3.8-27B-NVFP4` |
| [Fine-grained FP8](models.md#fine-grained-fp8-targets) | `Qwen/Qwen3.8-27B-FP8` |
| [Integers](models.md#integer-targets) of GPTQ, AWQ, AutoRound or compressed-tensors | `RedHatAI/Qwen3.8-27B-INT4`, `cyankiwi/Qwen3.8-27B-AWQ-INT4` |

The first start installs the Python dependencies and downloads the model and its
draft. Every start asks the Hub for a newer commit ([revisions](#revisions)),
loads the weights and warms up (`Warming up · 3 of 11 steps`). The first start
after an update takes a couple of minutes, as macOS compiles the GPU's programs.

Public repositories need no login. A private or gated one needs `HF_TOKEN` or
`hf auth login`, and a gated one its terms accepted on its Hub page.

Downloads come over Xet, Hugging Face's storage. One that fails, or stays under
50 KB/s for a minute before 256 MB of a file have come, starts again over HTTPS
from the files it finished. While nothing comes at all, Xet retries by itself,
which can take over 20 minutes. Where Xet is slow or stands still, use HTTPS
alone: `HF_HUB_DISABLE_XET=1 splash serve …`, or for the app
`export HF_HUB_DISABLE_XET=1` in `~/.zshrc` and open it again. A file over 50 GB
comes over Xet only.

Ctrl+C stops serving, and a second Ctrl+C stops the engine at once. Stop Splash
before you upgrade it.

### Engine restarts and sleep

Splash restarts an engine at once when it fails, or answers nothing for 30
seconds. If it fails again within 60 s of starting, the next restart waits 5 s,
and each one after that twice as long, up to 60 s. Splash stops restarting

- at once after a failure every restart would meet again: a refused setting, a
  Mac that cannot run Splash, missing or damaged model files, or GPU memory
  that another process holds;
- after the sixth failure in a row, each within 60 s of starting.

A restart refused for want of memory is not counted: it is tried again, at most
60 s apart, for as long as memory is short. When Splash stops restarting it logs
`Engine stopped · …`, answers waiting requests with 500 `engine_failed` and
exits:

| Exit status | Meaning |
| --- | --- |
| 0 | Stopped |
| 1 | The start failed |
| 2 | An argument was refused |
| 69 | The engine failed for good |
| 130, 143 | Stopped before the server ran |

A new server counts failures from none, so under launchd's `KeepAlive` set a
`ThrottleInterval`. `SPLASH_CRASH_TRACE=1` records a [crash
trace](internals.md#failures-and-crash-traces).

What requests see while the engine restarts:

- A new request gets 503 `engine_recovering` with a `Retry-After` ([errors](api.md#errors)).
- A request without output yet is run once more. One that had output, or whose
  second run fails, ends with 503 `runtime_unavailable`, or with an error event
  in an open stream.
- A request the engine was running at two failures in a row is refused with 400
  `request_quarantined` for an hour, or until the server restarts.
- A restarted engine may serve a shorter context, where the Mac's memory budget
  shrank; `/status` reports it as `capabilities.max_context_tokens`.

A failed engine that does not exit holds its memory, so no other is started
until it does: [`/health`](api.md#status-readiness-and-metrics) then reports 503.

Ctrl+C or SIGTERM lets running requests finish for up to `--shutdown-timeout`
(5 s), while new ones get 503 `server_shutdown`; a second signal ends them at
once. The engine then writes a [persistent cache](#persistent-cache)'s newest
points, for up to 6 s, and exits. Give a server 30 s before you kill it, as the
app does.

While requests run, Splash keeps the Mac from sleeping by itself, unless you
pass `--allow-idle-sleep`. The display may still sleep, and closing the lid or
choosing Sleep still sleeps the Mac; a request in flight goes on when it wakes,
and timeouts count only the time it was awake.

### Serve record

`splash serve` keeps its state in `serve-PORT.json` in the runtime directory
([files Splash writes](#files-splash-writes)), for the app or a supervisor to
read without HTTP. Beside it lies the lock the server holds, `serve-PORT.lock`,
which names its `pid`, `model`, `port` and `host`. The record is one JSON object
with the server's `pid` and its `phase`:

| `phase` | The server |
|---|---|
| `starting` | Prepares the model. |
| `loading` | Loads the tokenizer and the weights. |
| `warming` | Warms up; `warmup` counts `steps_done` of `steps`. |
| `ready` | Answers requests. |
| `recovering` | Restarts a failed engine ([engine restarts](#engine-restarts-and-sleep)) and refuses generation; `/status` still answers. Its memory falls and grows again as in a start. |
| `failed` | Has ended: `failure` gives the `kind` (`stopped` once it gave up restarting its engine), the `message` and, for a shortfall of memory or context, its `bound` and numbers. |

A killed server leaves its last record, so check that the `pid` runs or that the
lock is held. Ignore a phase you do not know: a later release may add one.

### Console

Status and request lines go to stdout, errors, warnings and the engine's lines to
stderr, in the order they came, so `2>&1` keeps one log. Status, request and
warning lines start with the local date and time, as `2026-12-25 23:59:59`. A
reader that stops reading never holds up a request: past 1024 waiting lines the
server drops lines, marks the gap with `Warning · N console lines dropped …` and
counts them in `/status` as `console.dropped_lines`.

Each request has a `Started` line, with its prompt tokens, those the cache held
and why the reuse ended there, and a `Done`, `Cancelled` or `Error` line under the
same number. `Retry · request N · after the engine restart` marks a request that
is run again, under a new number.

A client's probe (GET or HEAD) of a path no Splash API has is answered 404
without a line, as Claude Code and Hermes send some at each start.

### Shell completion

Homebrew installs the completions; a shell set up for Homebrew's completions
finds them. From a source checkout, source `install/completions/splash.bash` for
Bash, `install/completions/_splash` for Zsh after `compinit`, or
`install/completions/splash.fish` for fish.

Completion suggests commands, installed and suggested models
(`install/suggested-models.tsv`) and local paths, without network access.

## Server configuration

### Server options

`splash serve --help` lists every option with examples:

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | Required | The model, `OWNER/REPO`, or a GGUF's `OWNER/REPO:VARIANT`; with `--model-dir`, the name the API reports. See [upstream model loading](models.md#upstream-model-loading). |
| `--model-dir` | None | Serve a local GGUF file, or a folder with a GGUF or MLX model, without the Hub. See [local model files](models.md#local-model-files). |
| `--mmproj` | None | A local GGUF's vision projector; needs `--model-dir`. |
| `--lora` | None | A folder with a PEFT LoRA adapter to apply to the model. See [LoRA adapters](models.md#lora-adapters). |
| `--revision` | Default branch | The model's branch, tag or commit; a full commit stays fixed. See [revisions](#revisions). |
| `--draft-model` | The family's own DFlash2 draft | Another draft, a repository or a local folder. See [drafts](models.md#drafts). |
| `--draft-revision` | The draft's default branch | The draft's branch, tag or commit; a full commit stays fixed. |
| `--language-only` | Off | Serve text only, without loading the vision tower; images and PDFs are refused. Leaves more memory for context. |
| `--offline` | Off | Start the installed model without asking the Hub, as `HF_HUB_OFFLINE=1` does. In a source checkout the build then uses only installed packages and the wheel folders in `PIP_FIND_LINKS`, and ignores other pip settings. |
| `--port` | `SPLASH_PORT` or `8000` | HTTP port. |
| `--host` | `127.0.0.1` | Address to listen on: `0.0.0.0` for the network, `unix:PATH` for a UNIX socket. See [network and authentication](#network-and-authentication). |
| `--allowed-host` | None | Another name clients may reach the server by, e.g. `mymac.local`; repeatable. |
| `--allowed-origin` | None | A web page's or webview's origin that may call the API, e.g. `tauri://localhost`, or `'*'` for any; repeatable. |
| `--api-key` | `SPLASH_API_KEY` or none | Require this key on every route but the chat page, `/health` and `/ready`. |
| `--no-webui` | Off | Turn the chat page off. |
| `--max-memory` | Auto | The most memory Metal may take, e.g. `28G`. Set it to leave room for other applications or a second server. See [memory and context](#memory-and-context). |
| `--max-context` | Auto | The context limit, e.g. `100K` or `1M`. Set it for a shorter context, or to go past a Qwen model's 256K window, which turns YaRN on. See [memory and context](#memory-and-context). |
| `--weights` | `original` | How BF16 and F16 projections, experts and heads load: `original` as stored, `auto` as Q8_0, in about half the memory. Pass `auto` where a 16-bit model does not fit; other models load the same under both. See [16-bit weights](models.md#16-bit-weights). |
| `--kv-format` | `int8` | How the KV cache is stored: `int8`, or `bf16` for more precision at twice the memory; 4-bit is `nvfp4` on Qwen4-35B-A3B and `q4_gs32_zpf16` on Muse Glimmer. See [KV cache precision](#kv-cache-precision). |
| `--state-format` | `fp32` | How running requests' recurrent states are stored: `bf16` takes half the memory, for [many requests at once](#many-requests-at-once). See [state precision](#state-precision). |
| `--cached-states` | `int8` | How cached recurrent states are stored: `exact` keeps them unrounded, in about three times the room. See [state precision](#state-precision). |
| `--ple-memory` | Auto | Qwen3.8-Flash-Next and Qwen4-35B-A3B: memory for rows of the PLE table, which stays on the SSD, e.g. `2G`; `off` loads the whole table. The same for Mistral 5 Nano's token table. See [PLE table streaming](#ple-table-streaming). |
| `--ple-file-cache` | `auto` | Whether macOS keeps the PLE rows read from the SSD in its file cache, outside `--max-memory`: `on`, `off`, or `auto`, only for an MLX checkpoint on a Mac of 48 GB or more. See [PLE table streaming](#ple-table-streaming). |
| `--expert-memory` | Auto | MoE models: memory for the experts, e.g. `16G`; the others are read from the SSD when a token needs them. `off` loads them all; auto loads them all where they fit. See [streamed experts](#streamed-experts). |
| `--expert-file-cache` | `off` | `on` lets macOS keep streamed experts it read in its file cache, outside `--max-memory`. Try it where the experts in use are many more than `--expert-memory` holds. See [streamed experts](#streamed-experts). |
| `--sparse-kv-memory` | Auto | Qwen3.8-Flash-Next and Qwen4-35B-A3B: memory for KV read back from the SSD, e.g. `1200M`. See [KV on the SSD](#kv-on-the-ssd). |
| `--idle-release` | `10m` | Time without a request before Splash frees the model's memory; the next request loads it again. `off` keeps it. Chats are written to the SSD cache first, the oldest first. A cache too small for all of them keeps the newest; once `--max-cache-disk-writes` is spent, those not yet written are lost. 80,000 tokens take about 0.9 GiB with Qwen4-35B-A3B ([size](#ssd-cache)). |
| `--max-cache-disk` | `auto` | Size of the SSD cache: `auto` takes a quarter of the free space, at most 32 GiB; a size such as `16G`; `0` turns it off. See [SSD cache](#ssd-cache). |
| `--max-cache-disk-writes` | `0` (no limit) | The most the SSD cache writes a day on average, e.g. `200G`, to spare the drive. See [SSD cache](#ssd-cache). |
| `--cache-history-spacing` | `8K` | Tokens between the points of older turns that the SSD cache keeps, from `4K`. Less makes a turn you edit or regenerate quicker, and writes more. |
| `--persistent-cache` | Off | Keep the SSD cache across restarts, encrypted. See [persistent cache](#persistent-cache). |
| `--cache-dir` | `~/Library/Caches/Splash/prefix-cache` | The persistent cache's folder; needs `--persistent-cache`. |
| `--served-model-name` | None | Another model name the API accepts; repeatable. See [API model aliases](#api-model-aliases). |
| `--announce-served-name` | Off | Report the first `--served-model-name` in responses; needs `--served-model-name`. |
| `--sampling-default` | None (the served family's published `temperature`, `top_p`, `top_k` and `min_p`; the neutral value for the rest) | Value of a sampling field that a request leaves out; repeatable, e.g. `temperature=0.6`. See [sampling](api.md#sampling). |
| `--reasoning-effort` | `SPLASH_REASONING_EFFORT` or each request's own | Effort of every Chat, Responses and Messages request, whatever the request asks; `none` (or `off`) turns thinking off where the model can. See [default reasoning effort](#default-reasoning-effort). |
| `--default-reasoning-effort` | `SPLASH_DEFAULT_REASONING_EFFORT` or the template's | Effort of Chat and Responses requests that set none. See [default reasoning effort](#default-reasoning-effort). |
| `--thinking-token-budget` | `SPLASH_THINKING_TOKEN_BUDGET` or none | The most tokens a request may think, where it sets no budget itself. See [thinking token budget](#thinking-token-budget). |
| `--thinking-end-text` | `SPLASH_THINKING_END_TEXT` or the template's close | Text that ends the thinking when the budget runs out, with `</think>` last. See [thinking token budget](#thinking-token-budget). |
| `--strict-thinking` | `SPLASH_STRICT_THINKING` or off | Keep a model from ending its turn while it still thinks: `auto` in requests with tools, `on` in all. Try `auto` where an agent stops without an answer. See [strict thinking](#strict-thinking). |
| `--chat-template-file` | The model's own | A Jinja chat template to use instead of the model's. See [custom chat templates](models.md#custom-chat-templates). |
| `--max-request-size` | `128M` | Largest HTTP request body. See [request limits](api.md#request-limits-and-timeouts). |
| `--max-image-pixels` | `4194304` | Maximum resized pixels per image. An image's vision scratch grows with its patches (pixels / 256), to about 600 MiB at the default for Qwen's tower and about 500 MiB for Inkling 2's. For Inkling 2, which pads an image rather than resize it, pixels / 256 is the most 20-pixel patches an image keeps its size within: 16,384 at the default, which is 4,096 tokens or about 6.5 megapixels; for Muse Glimmer, pixels / 1,024 is the most 28-pixel tokens it resizes an image into, 4,096 at the default, and pixels / 4,096, at most 256, is the most 56-pixel tokens it resizes a video's frame into ([Vision](models.md#vision)). |
| `--request-timeout` | None | Time a request may take from its arrival; a request's own `timeout` can only shorten it. |
| `--shutdown-timeout` | `5` | On a stop, the time requests the engine runs get to finish while new and waiting ones get 503 `server_shutdown`: seconds, at most 15; 0 or `off` ends them at once. Five seconds give a stream 400 to 500 more tokens at four busy lanes (80 to 100 tokens a second each on Qwen3.6-35B-A3B, 48 GB M5 Pro), about 1,000 alone, and keep a model switch in the app short. |
| `--queue-size` | `auto` | Requests admitted at once, running or waiting; more get 503 with `Retry-After`. `auto` admits twice `--max-concurrent-requests` and at least 32 (32 up to 16 lanes, 128 at 64); a size set below `--max-concurrent-requests` is raised to it, with a warning at the start. |
| `--max-concurrent-requests` | `4` | Requests the engine runs at once, its lanes: 1 to 64. More let more clients be answered together, each slower, and take memory: a lane's share of the decode arena from the start, and a state for each request that runs. Where memory holds fewer requests than there are lanes, the others wait, and the start says how many run at once. See [many requests at once](#many-requests-at-once). |
| `--decode-share` | `0.5` | Decode time owed per unit of prefill time while other requests generate. Under a backlog of prompts and streams, decode gets about SHARE / (1 + SHARE) of the GPU's time, a third at the default, and more where one decode cycle takes longer than the time a unit owes it, as with many requests: up to about half, as `--decode-gap` bounds a cycle beside a waiting prompt. Under closed-loop load, where clients send their next request once the last is answered, that is no cap on throughput, which follows from the requests answered and their prompts' rows. A request waiting for memory on its way back is owed decode time too, and the prompt's next unit waits for that memory until its last unit has ended for as long as it took, at most `--decode-gap`. Higher keeps their output faster during a long prompt and slows that prompt; `0` alternates one command each. It also counts in how long later arrivals may keep a prompt waiting (`--decode-gap`). |
| `--decode-gap` | `500` | The longest a prompt's prefill runs at once while requests of its priority or a higher one generate, in whole milliseconds from 1 to 30,000. Their wait between two token events stays within about that and one decode cycle, which keeps within it too while such a prompt waits. Lower keeps their output smoother and slows that prompt. See [prompts beside running requests](#prompts-beside-running-requests). |
| `--gpu-share` | `100` | The target share of GPU time, a whole percent from 50 to 100. Below 100 each prefill or decode command owes a pause of its duration times `(100 / PERCENT − 1)`. Once the commands owe 50 ms, the engine holds admission and planning back for all they owe. A command's time runs from its plan to its end, including waits for the server's masks or the SSD cache's reads. A draft-ahead tail can still run as a pause begins. 75 decodes at 70-75% of the speed at 100 and 50 at 44-50%; the GPU's power falls as much, and a MacBook Pro's fans slow by a third and by almost half. It refuses less than 50, which already halves the GPU's power. `POST /v1/gpu-share` changes it while the server runs, and `/status` reports it and the time the engine waited (`gpu_share`). See [GPU share](internals.md#gpu-share). |
| `--disable-ane` | Off | Prefill on the GPU alone. By default, a dense model can also use the Neural Engine for long prompts when that is faster. A [LoRA adapter](models.md#lora-adapters) that changes any dense FFN projection keeps prefill on the GPU. See [Neural Engine prefill](internals.md#neural-engine-prefill). |
| `--recalibrate-ane` | Off | Calibrate the Neural Engine's share of long prompts again at this start instead of taking the one this Mac kept, as after a start beside another client of the Neural Engine; needs the Neural Engine, which `--disable-ane` turns off. See [Neural Engine prefill](internals.md#neural-engine-prefill). |
| `--activations` | `auto`; Inkling-2: `bf16` | On M5 and later Macs `auto` rounds activations to int8 in prompt chunks of more than 64 rows, in attention over INT8 KV, and while some Muse Glimmer files and, on an M5, Ternary-Bonsai write. `bf16` avoids that loss of precision: choose it for evaluations, for bf16 parity, or beside a LoRA adapter on Muse Glimmer's attention. Inkling-2 reads prompts faster with `auto`, less exactly. See [activation precision](#activation-precision). |
| `--loop-adapter` | none | A looped Qwen4 adapter's folder, `loop_adapter_mlx.json` and `loop_adapter_mlx.safetensors` as [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) ships them (its `mlx/default_t2` or `mlx/default_t3`), local or as `OWNER/REPO:FOLDER`, fetched at start: the target runs the loop the manifest names, its middle layers two or three times a token. Qwen4-35B-A3B alone; see [loop adapters](models.md#loop-adapters). |
| `--verify-rows` | `auto` | The rows decode cycles verify: `auto` gives each cycle the step of the most expected accepted tokens per cost, by the costs the Mac measured at a start and what its cycles show a long history adds to them, or by its cycles' times alone where the target's experts stream, which is faster but makes greedy and seeded outputs vary from run to run; `all` verifies up to eight rows a request in every cycle, whatever output it has left, so those outputs repeat when a request runs alone with the same cached prefixes, memory to spare and any Neural Engine split still serving, though a repeat the prefix cache serves can differ from its first run (to compare cold runs, give each request a fresh `cache_salt`); on a target whose experts stream, its steps of five lanes or more pass the expert store's 32 rows and load their experts in two rounds or more, as many as their rows may route experts. See [drafts](models.md#drafts) and [sampling](api.md#sampling). |
| `--burst-edit` | `off` | With `on`, a single lane copying from its history can skip neural drafting. The target checks a window of up to 256 rows in decode blocks of at most 16. Fully accepted windows grow. Edits can shrink the next window or return control to the draft. Constraints, penalties and thinking cutoffs keep normal drafting. Failed matches can cost time. Changing verification shapes can change output. See [status](api.md#status-readiness-and-metrics). |
| `--allow-idle-sleep` | Off | Let the Mac sleep automatically while requests run; by default it stays awake until they finish (the display may still sleep). |

Sizes are bytes, or a number with a `K`, `M` or `G` suffix in binary units: `28G`,
`28GB` and `28GiB` all mean 28 GiB, and `2.5G` works too. Token counts are a
number, or one with `K` (1024 tokens) or `M` (a million): `100K` is 102,400
tokens. Durations (`--idle-release`, `--request-timeout`) are seconds, or a
number with `s`, `m` or `h`, such as `90s` or `1.5h`. `auto` names the default of
the memory and cache sizes.

`POST /v1/memory/release` frees the model's memory at once, also under
`--idle-release off` ([endpoints](api.md#endpoints)).

### Many requests at once

A larger `--max-concurrent-requests` gives more clients their first token soon and
raises the total speed, while each answer runs more slowly. How far the total
grows depends on the model: on a 16-core M5 Pro, Qwen3.6-35B-A3B in MLX 4-bit
goes from about 465 tokens a second at 4 requests to 1,000 at 24, Qwen3.8-27B
from about 245 to 310 at 16 and no further.

Each running request holds a state beside its KV, and with many short requests
the states fill the memory first:

| Model | A request's state | With `--state-format bf16` |
| --- | ---: | ---: |
| Qwen4-35B-A3B | 161 MiB | 101 MiB |
| Qwen3.6-35B-A3B | 200 MiB | 140 MiB |
| Qwen3.8-27B | 394 MiB | 250 MiB |
| Muse Glimmer 1.5 | 47 MiB, and at least 85 MB of KV | the same |
| Mistral 5 Nano | 129 MiB | 104 MiB |

Where memory holds fewer requests than `--max-concurrent-requests`, the others
wait, and so they do while other applications hold what they need. The start then
says how many run at once, at the full context and at 4K, 16K and 32K tokens each, and
what would hold more: a larger `--max-memory`, a smaller `--max-context` or
`--expert-memory`, `--state-format bf16`, or `--language-only`. `/status` reports the
same in
[`memory_plan.budget`](api.md#status-readiness-and-metrics).

For 32 requests or more on a Mac whose memory limits them:

```sh
splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M \
  --max-concurrent-requests 64 --state-format bf16
```

On a 48 GB M5 Pro with 64 clients sending short prompts, `bf16` states brought the
median first token from about 1.0 s to 0.6 at the same speed, for some
[precision](#state-precision).

### Prompts beside running requests

While other requests generate, a long prompt is read, and its images are encoded, in
pieces of about `--decode-gap`, so that their answers go on in between. A shorter gap
keeps the answers smoother and slows the prompt. The least piece is 512 tokens, which a
27B may read more slowly than the gap; there a lower value only shortens the writing
steps. `--decode-share` sets how the time is shared.

A prompt may wait behind later, shorter ones for 2.25 s at the defaults, or up to
two minutes where it takes longer than 0.75 s to read itself. `/status` counts
longer pauses by their cause (`metrics.decode_gap_causes`).

### Network and authentication

The server listens on `127.0.0.1:8000`. To accept connections from the network:

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --host 0.0.0.0 --api-key YOUR_KEY
```

**Without an API key any device that reaches the server can use it**, and the
server warns at startup. Plain HTTP leaves the key and the prompts readable on
the network, so use it only on a network you trust. From elsewhere, reach the
server over a private network such as Tailscale or through an HTTPS proxy, with
an API key and `--allowed-host` for its name there; do not forward a port from
the internet.

Clients connect to the Mac's IP address. To let them use a name, such as the
Mac's `.local` name, a DNS name or a proxy's, add `--allowed-host NAME`; a request
under any other name gets 403, which names the flag. This keeps out web pages
that point a DNS name at your server. It does not limit who may connect.

The chat page works from other devices too: open `http://192.168.1.50:8000/`,
with your Mac's address, as some Android networks do not resolve `.local` names.
A Mac that sleeps does not answer. Behind a proxy that serves the page under a
path, such as `https://example.com/splash/`, and strips the path, open it with
its trailing slash.

**API key.** `SPLASH_API_KEY` in the server's environment, or `--api-key KEY`,
requires a key. Clients send `Authorization: Bearer KEY` or `x-api-key: KEY`; one
that sends both needs the key in both. Only the chat page, `/health`, `/ready`
and browsers' `OPTIONS` requests stay public. The chat page asks for the key and
does not store it. Without a key the server ignores any key a client sends.

**Browser apps.** A page served elsewhere, or an app's webview such as Jan's,
needs its origin admitted: `--allowed-origin tauri://localhost` or
`--allowed-origin http://localhost:3000`, repeated for more, or `'*'` for all.
Other origins get 403, which a page sees as a network error, so the server prints
the refused origin and the flag. Patterns such as `http://*.example.com` are
refused. A `file://` page sends `Origin: null`, which only `'*'` admits. With
`'*'` every page open in a browser that reaches the server can use it, so set
`--api-key` too.

**UNIX socket.** `--host unix:PATH` listens on a socket file instead of a port, so
that file permissions decide who connects:

- A client needs write permission on the socket and search permission on its
  folder. Keep it in a folder only you can write to.
- `PATH` is at most 103 bytes; a relative one counts from the current folder.
- One server serves a path; it holds `PATH.lock` beside the socket, which stays
  after a stop. A start replaces a socket a killed server left, and refuses one
  that still answers, a file of another kind or a symbolic link.
- `--port` still names the server's [record](#serve-record), so give two socket
  servers two ports.
- Clients name the server `localhost` or an `--allowed-host` name:
  `curl --unix-socket PATH http://localhost/health`.
- The [agent commands](#agent-launchers) and the app use TCP: forward a loopback
  port to the socket for them.
- A sandbox must let the server bind and accept at `PATH` and write `PATH` and
  `PATH.lock`.

**Several servers.** `--port 8001` or `SPLASH_PORT=8001` selects another port, for
the server and for the agent commands (`splash pi --port 8001`). Each server
plans its memory as if it ran alone, so give each a `--max-memory` that leaves
room for the others: **when nearly all memory is held for the GPU, macOS can
freeze and restart.** A server that released its weights while idle needs that
room again: else its requests wait for up to 30 s and fail with
`resource_timeout`.

### Memory and context

Splash sizes memory and context by itself when it starts, and the startup lines
say how. Its Metal budget is what macOS recommends for the GPU, at most nine
tenths of the Mac's memory. `--max-memory`, such as `--max-memory 28G`, sets a
smaller budget, which leaves other applications room whatever they need later,
or, on a Mac whose GPU limit was raised (`iogpu.wired_limit_mb`), a larger one.
The budget covers Metal's memory, not the whole process.

The budget goes to the weights first, then to the KV of a context. A MoE model
whose experts do not fit beside 64K tokens of context keeps some of them on the
SSD ([streamed experts](#streamed-experts)), so a long `--max-context` can make it
slower. A dense model gets the context that is left. If the model does not fit, the
start prints a memory breakdown and stops before it loads anything.

The context limit
is the model's native window, 256K tokens for the Qwen families and Flint,
1,048,576 for Qwen4-35B-A3B, Muse Glimmer and Mistral 5 Nano and 1,010,000 for
Inkling 2, when the budget holds it beside the weights and,
unless `--disable-ane`, the largest
[Neural Engine split](internals.md#neural-engine-prefill) of a dense model, and
otherwise what the budget holds. `--max-context` sets it, such as
`--max-context 100K`; one the memory cannot hold stops the start with the most it
can. The startup summary, `/status` (`maximum_context_tokens`, and what bounds it
in `memory_plan.budget.context_bounds`) and `/v1/models` (`max_model_len`,
`context_length`) report the limit. A client may set a smaller one.

Qwen3.8-Flash-Next and Qwen4-35B-A3B keep the KV of long requests on the SSD
([KV on the SSD](#kv-on-the-ssd)), so their context also follows the free disk
space at the first start.

**Past 256K tokens.** On the Qwen models with a 256K window, a larger
`--max-context`, up to 1,010,000 tokens, turns on YaRN RoPE scaling. It applies to
every request and changes answers at every length, so pass more than 256K only
when a request needs it. Each such context has a persistent cache of its own.
Flint and Inkling 2 cannot be stretched, and Qwen4-35B-A3B and Muse Glimmer need
no stretching. Long prompts are slow to read: on an M5 Max the 35B reads a million
tokens in about 45 minutes and then writes at about a quarter of its usual speed,
and the 27B takes about half an hour for 512K.

**Muse Glimmer** takes 6,864 bytes of KV a token in INT8, 13,312 in BF16 or 4,160
in [4-bit](#kv-cache-precision), beside 85 MB for each running request. It slows
as the context grows.

**When memory is short:**

- A start waits up to 30 s for memory that other applications hold (`Waiting for
  sufficient available memory to start`), then fails with `not enough free memory
  to start (…)`. Close other applications, or pass a smaller `--max-memory`.
- A running request waits for memory; beside others, one of them gives way and
  goes on later. A request that does not fit even alone gets 400
  `context_length_exceeded`, which says what helps: a shorter conversation, a
  larger `--max-memory`, or for images a smaller image or `--max-image-pixels`
  ([errors](api.md#errors)). A smaller `--max-context` does not help.
- Images take memory outside `--max-memory`: up to 512 MiB, or about 3.4 GB with
  Muse Glimmer, which takes video ([images and PDFs](api.md#images-and-pdfs)).

### PLE table streaming

Qwen3.8-Flash-Next and Qwen4-35B-A3B look up a few rows of a large table, the PLE
n-gram table, for each token: 28.8 GB in Flash-Next's IQ4_NL GGUF, 11.5 GB in
Qwen4-35B-A3B's. By default the table stays in the model's file on the SSD, and
the rows a request needs are read into a cache in memory.

- `--ple-memory auto`, the default, sizes the cache for the rows of a 128K-token
  prompt (227 MiB for Flash-Next's IQ4_NL), less where memory is short. More does
  not help: caches up to 2 GiB found as many rows, and the experts use the memory
  better.
- `--ple-memory 2G` sets the size. One smaller than a prompt's read-ahead is
  refused, and one that holds the whole table loads it.
- `--ple-memory off` loads the whole table. So do a GGUF whose table is NVFP4 or
  rotated, for which a size is refused.

Mistral 5 Nano has no such table, but its token table, 1.6 GB, is read the same way:
`auto` keeps it on the SSD until every expert and the longest context fit beside it.

`--ple-file-cache` decides whether macOS keeps the rows read in its file cache,
from which a later server finds them too. The pages lie outside `--max-memory`;
macOS takes them back as it needs them, and Splash drops them under memory
pressure. `auto` does so only for an MLX checkpoint on a Mac of 48 GB or more, as
its rows take three reads each; a GGUF's take one, which the file cache did not
make faster. `off` reads every row from the SSD. Other models ignore both options.

The model's file must not change while it is served: Splash checks it, and a write
to it or a failed read restarts the engine. `/status` reports the cache under
[`streamed_table`](api.md#status-readiness-and-metrics).

### Streamed experts

A mixture-of-experts model uses a few of its experts for each token. Where memory
cannot hold them all, Splash keeps as many as fit and reads the others from the
model's files on the SSD when a token needs them. It serves a model larger than
memory this way, more slowly than one that fits: `splash serve --model
mlx-community/Qwen3.8-Flash-Next-4bit` runs on a Mac that cannot hold its 104 GB.

- `--expert-memory auto`, the default, loads every expert where they fit beside
  the first 64K tokens of context. Otherwise the experts take the memory the
  context leaves and give up to 15% of it back, or on a model with [KV on the
  SSD](#kv-on-the-ssd) what a long request needs, while requests or the Mac need
  it. The log says so (`Expert store gave back`, `Expert store took back`).
- `--expert-memory 16G` keeps exactly that much for experts and never gives any
  back. A size below one layer's experts is refused.
- `--expert-memory off` loads every expert, or refuses to start.

Experts that all load give nothing back. Where they only just fit, requests may run
one after another beside other applications; a store a few gigabytes smaller than the
experts leaves room for several. One request then writes a few percent more slowly, and
a short prompt's first token can take a tenth to a quarter longer.

`auto` leaves room for one context of 64K tokens. On a model whose requests hold much
state, as Mistral 5 Nano's 129 MiB, fewer than `--max-concurrent-requests` then run at
once, and the next waits for one to end; the start's log says how many. A set size a
little below what `auto` takes leaves room for more. Mistral's UD-IQ2_XXS with images on
a 36 GB M5 Max:

| | `auto` | `--expert-memory 18G` |
| --- | ---: | ---: |
| Requests at once of 4K, 16K and 32K tokens | 3, 2, 1 | 4, 4, 3 |
| Context | 82K | 164K |
| First token of the fourth of four short chats | 2.5–3.5 s | 0.4–0.5 s |
| Four chats, in all | 190–228 tokens a second, by their texts | 220–235 |
| First token of a 2K prompt alone | 0.55–0.58 s | 0.56–0.62 s |
| First token of a 1540 x 1540 picture beside a reply | after the reply's end | 4.1–4.2 s |

By `auto` a picture of about 1 megapixel or more waits so. With the set size, follow-ups
of several chats also find their state in the cache more often. On 48 GB the size for IQ3_XXS is `27G`, by the memory plan; on a 24 GB M6 `7600M` did it for UD-IQ2_XXS.

More memory for experts makes a streaming model write faster, so close other
applications, or lower `--max-context` where you do not need it. A program that
takes several gigabytes at once can make macOS swap for a moment; a smaller
`--max-memory` keeps that room free.

The first image a model with vision reads takes 0.08 to 0.45 s longer, up to a second with Mistral 5, and
replies being written pause as long: until then the vision tower's memory holds
experts.

`--expert-file-cache on` lets macOS keep the experts read in its file cache,
outside `--max-memory` and up to about the size of the expert files, until memory
runs short. It helps where the experts a conversation uses are many more than
memory holds; a read that finds nothing there takes longer, so it is off by
default.

Do not change the model's files while they are served: a changed file or an
expert that cannot be read, tried twice, restarts the engine. `/status` reports
the experts under [`streamed_experts`](api.md#status-readiness-and-metrics).

### KV cache precision

`--kv-format` selects how the model's KV cache is stored. Restart to switch:

```bash
splash serve --model mlx-community/Qwen3.8-27B-4bit --kv-format bf16
```

| Format | Models | Use |
| --- | --- | --- |
| `int8` | All | The default. |
| `bf16` | All | Most precise; about twice the memory, and slower at long contexts. |
| `q4_gs32_zpf16` | Muse Glimmer 1.5 | 320 bytes a token in each of the 13 full-attention layers in place of 528; the sliding-window layers and the draft use BF16, which at short contexts can outweigh the saving. |
| `nvfp4` | Qwen4-35B-A3B | About 1.7 times the context in the same memory (6,400 bytes a token in place of 11,040). |

```bash
splash serve --model meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K --kv-format q4_gs32_zpf16
```

The 4-bit formats are the ones these models were trained with; any other model
refuses them. Keep `int8` where the context fits: `nvfp4` moves Qwen4-35B-A3B's
next tokens about 2.3 times as far from BF16 KV as INT8 does (mean KL 0.024, 0.028
and 0.035 at 8K, 32K and 122K tokens, against 0.010, 0.013 and 0.016). Tests with
a right answer showed no clear loss up to 122K; longer contexts were not measured.

On M5 and later Macs, INT8 KV also rounds the attention's queries to INT8 over
longer histories, except on Muse Glimmer and Mistral 5. First tokens at 32K to 64K
come 4 to 7% sooner, at 1.37 times the KL of INT8 KV alone on Qwen3.8-27B.
`--activations bf16` turns that off.

The [SSD cache](#ssd-cache) keeps every format as it is, and each has its own
[persistent cache](#persistent-cache).

### Activation precision

On M5 and later Macs `--activations auto` rounds activations to int8 in:

- prompt chunks of more than 64 rows, through weights in
  [these formats](internals.md#int8-activation-prefill), and longer ones through
  a MoE model's experts;
- attention over [INT8 KV](#kv-cache-precision), except Muse Glimmer's and Mistral 5's;
- on an M5, decode steps and prompt chunks of up to 64 rows of Ternary-Bonsai;
- every step of Muse Glimmer's INT4-Q4_K GGUF and MLX 4- and 5-bit files in
  groups of 64.

It also holds the residual streams of Qwen4-35B-A3B and Qwen3.8-Flash-Next in
bf16, not fp32.

| Model | `auto` takes off | KL | `bf16`'s own |
| --- | --- | --- | --- |
| Qwen3.8-27B MLX 4-bit | about a quarter of the time to the first token | 2.2e-3 (GPU alone) | |
| Qwen3.8-27B UD-Q4_K_M | | 0.8e-3 | 0.4e-3 |
| Qwen3.6-35B-A3B UD-Q4_K_M | | 4.7e-3 | 3.3e-3 |
| Ternary-Bonsai | up to a third of its projections' time, from three requests writing at once (20-core M5 Pro, 32-core M5 Max) | 2.8e-4 | |
| Muse Glimmer INT4-Q4_K | 30-32% of prompts' GPU time, 1.4K to 32K tokens (32-core M5 Max) | 4.1e-3 to 9K, 5.8e-3 to 30K | 1.3e-3 to 9K |
| Muse Glimmer IQ3_XXS | 34-40% of prompts' GPU time, 1.4K to 8K (12-core M6) | 1.4e-2 | 0.9e-2 |
| Qwen4-35B-A3B UD-Q4_K_M | 15% of prompts of 2K tokens, 19% of 8K and 33K (32-core M5 Max) | 2.2e-2 | 1.7e-2 |
| Qwen4-35B-A3B MLX 4-bit | 23% of prompts' time, 4K to 98K tokens (32-core M5 Max) | 1.2e-2 | 1.0e-2 |
| Qwen4-35B-A3B UD-Q2_K_XL | 16% of prompts' time, 4K to 98K tokens (32-core M5 Max) | 6.9e-3 | 5.7e-3 |
| Qwen3.8-Flash-Next UD-Q2_K_XL | 1% where its experts stream from the SSD (36 GB M5 Max) | 5.9e-3 | 5.2e-3 |
| Flint UD-Q4_K_XL | 15% of prompts' time, 4K to 24K tokens (32-core M5 Max) | 7.6e-2 | 6.0e-2 |
| Mistral 5 Nano IQ3_XXS | 8-9% of prompts of 2K to 30K tokens, some of its experts streaming (16-core M5 Pro) | 4.3e-3 | 4.3e-3 |
| Inkling-2 UD-IQ3_XXS, `bf16` by default | 10-12% of prompts of 1.4K to 8K (12-core M6) | not measured; UD-Q4_K_M's, its experts in bf16, 0.14 after 4K tokens and 0.29 after 32K | |

KL is how far, on average, `auto` moves the next tokens from `bf16`'s; `bf16`'s own, how
far another cut of the prefill does. Mistral 5 Nano's is from the model with the 8-bit
inputs its publisher serves, which `bf16` is as far from. The true tokens stayed as
likely on Muse Glimmer, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Flint
([measurements](internals.md#auto-against-bf16)); Qwen3.5-122B-A10B was not
measured.

Muse Glimmer's publisher trained its INT4 weights, not its other files, with INT8
inputs. Pass `--activations bf16` for evaluations, and beside a [LoRA
adapter](models.md#lora-adapters) on Muse Glimmer's attention, where rounding can take
much of the adapter's change away. A few steps stay rounded under `bf16`: two of
[sparse attention](internals.md#sparse-attention) over long histories, Mistral 5's
[ranking of tokens](internals.md#attention-over-selected-tokens) past 2,048, and the
Neural Engine's (`--disable-ane`). Each setting has its own [persistent
cache](#persistent-cache), and the start's `Runtime precision` line names what runs.

### State precision

The Qwen models and Mistral 5 Nano carry a recurrent state beside their KV. Two
options set how it is stored; restart to switch:

- `--state-format bf16` rounds the state of running requests and halves its
  recurrent part, so that memory runs [more requests at
  once](#many-requests-at-once). The default, `fp32`, is the precision the models
  ask for.
- `--cached-states exact` keeps cached states unrounded. The default, `int8`,
  takes 47 MiB a state in place of 153 for Qwen3.8-27B and 20 in place of 64 for
  the 35B, so memory and the [SSD cache](#ssd-cache) hold about three times as
  many. The rounding moved the 27B's next tokens by a mean KL of 1.1e-4, less than
  reading the same prompt in other pieces does, and it does not build up over a
  conversation.

Even `exact` need not repeat a cold request's output ([repeating an
output](api.md#repeating-an-output)). The two values keep separate persistent
caches.

### SSD cache

When memory runs short, the SSD cache keeps cached prompts on the SSD, and a request
that matches one reads it back instead of computing it again. It is on by default
and lasts until the server stops, unless you pass
[`--persistent-cache`](#persistent-cache). Turn it off with `--max-cache-disk 0`; a
request that runs out of memory then starts its prompt over, and Qwen4-35B-A3B and
Qwen3.8-Flash-Next serve only the context memory holds ([KV on the
SSD](#kv-on-the-ssd)).

**Size.** `--max-cache-disk auto` takes at most a quarter of the volume's free
space and at most 32 GiB, and always leaves 10 GiB free (5% of a volume under
200 GiB). It shrinks as other files fill the volume and grows back. A size such as
`16G` is held as given while the volume keeps that space free. Free space is what
`df` reports, not the Finder's larger figure. A full cache gives up older turns
and copies of what memory also holds first, and the newest point of each
conversation last.

- The cache needs a volume that takes back freed blocks, as APFS does. On HFS+ or
  exFAT its files stay as large as they grew.
- While a Time Machine snapshot holds the cache's freed blocks, a cache with a
  size can use up the space it should leave.
- On a network volume only the size limits it.
- The files are deleted as they are created, so no folder lists them and macOS
  counts them as System Data; the space returns when the engine exits. They are
  encrypted under a key that only the engine's memory holds.

**Writes.** While memory is not short, the cache writes only before `--idle-release`
frees that memory, for a request whose [KV goes to the SSD](#kv-on-the-ssd), or
where it is [persistent](#persistent-cache). To spare the drive,
`--max-cache-disk-writes 200G` caps what it writes a day on average, at most a
quarter of that at once; every start of the engine begins with that quarter. While
the budget is spent, nothing more is written: a conversation that leaves memory loses
its newest turns and computes them again. Only a request whose KV goes to the SSD
writes past it. Look at `disk.written_last_day_bytes` in `/status` to choose a
budget.

**Older turns.** A turn you regenerate or edit starts again from the nearest point
kept, one every `--cache-history-spacing` tokens (8K).

The cache needs memory for one state, 20 MiB for the 35B and 47 MiB for the 27B:
about 1,500 tokens of context on a 24 GB Mac with the 27B. `auto` stays off where
that would cost context, or where the volume has too little room; the start says
why, and `/status` keeps the reason in `disk.off_reason`. `/status` reports the
cache under [`disk`](api.md#status-readiness-and-metrics).

### Persistent cache

`--persistent-cache` keeps the SSD cache across restarts, upgrades and crashes, so
that conversations go on without reading their prompts again. `--max-cache-disk`
sizes it, and it cannot be combined with `--max-cache-disk 0`.

**It is encrypted.** The KV, the states, their records and `splash-replies`, up to
64 MiB of the newest replies, are written under keys made from `thinking.key` in the
[data directory](#files-splash-writes), which only your user can read. A copy of the
cache without that file cannot be read. Whoever has both can read it, and so can any
program that runs as you; on a lost Mac, FileVault is what protects the two. Keep
`SPLASH_DATA_DIR` off the drive that `--cache-dir` names. The encryption hides the
cache; it does not prove that nobody changed it. Without its key, or with another,
the cache starts empty, and what it held is deleted.

The cache lies in `~/Library/Caches/Splash/prefix-cache`, in folders only your user
can open; set another place with `--cache-dir`. Time Machine leaves the folder out
where Splash created it. To delete the cache, stop the server and delete the folder.

- Each model has a cache of its own, and so does each setting that changes its
  results: `--weights`, `--kv-format`, `--cached-states`, `--activations bf16`,
  `--disable-ane` on a dense model, a `--max-context` past 256K, a LoRA or loop
  adapter. All share the one limit: caches no server uses go first, the least
  recently used first. Servers that run at once each keep to a limit of their own.
- Every start deletes caches nobody used for 14 days, and at once the unencrypted
  ones of 1.9.2 and older, unless a server holds them; of these the log and the Mac
  app say how much went. It looks in the default folder and in the one that
  `--cache-dir` names.
- Some upgrades start the cache empty once, as 1.9.3 does.
- One server holds a cache at a time. Another waits 20 s and then uses temporary
  files, as `auto` does on a network volume or one with too little room.

**After a crash.** The cache writes a conversation's newest point every 2,048
tokens, whether memory is short or not, so a crash loses about that much and the
last turn. A clean stop writes the rest, for up to 6 s. A power loss can also lose
what macOS had not written yet. A cache too small for your conversations keeps less:
once it is full, new points may be refused, and a crash can lose a whole
conversation. `/status` shows it: `disk.used_bytes` at `disk.limit_bytes` while
`disk.write_behind.refused` rises. A larger `--max-cache-disk` cures it.

After two starts in a row that fail within their first minute, the next begins
with an empty cache.

### KV on the SSD

Qwen3.8-Flash-Next and Qwen4-35B-A3B read only selected parts of a conversation at
each step, so the KV of a long request can stay in the [SSD cache](#ssd-cache)
while memory keeps an index of it. This gives them their full window on Macs whose
memory holds much less. It needs no option, and turns off with
`--max-cache-disk 0`.

- A request keeps its KV in memory where it fits; only a longer one uses the SSD.
  The outputs are the same, bit for bit, for the same schedule and cache hits.
- A request of 1,010,000 tokens takes 13.5 GB, about 24 GiB of free disk with the
  space the cache leaves free. With less, the start serves a shorter context.
- Where the SSD has no room, a request waits for others to end, has its output
  shortened (Messages: `model_context_window_exceeded`), or is refused with 400
  `context_length_exceeded`.
- These writes count toward `--max-cache-disk-writes`, but a running request may
  go past it once. Until the budget has refilled, further long requests may get
  503 `kv_write_budget` with a `Retry-After`.
- KV that cannot be read back fails only its request, with 503 `kv_unreadable`; a
  retry computes it again.
- The next turn goes on from there without reading the conversation again, and
  with `--persistent-cache` after a restart too.

`--sparse-kv-memory` sets the memory for the parts read back. Auto takes what is set
aside for reading history anyway; a size below the floor, or beyond what the plan
leaves, is refused with both figures. A long prompt whose history is on the SSD is
read alone. `/status` reports all this under `kv_spill` and
`memory_plan.budget.kv_spill`, and the start names the context and what bounds it.

## Model storage

`splash list` shows the installed models with their sizes and commits, and which
lack files, not the files you serve with `--model-dir`. `splash remove MODEL` asks,
then deletes a model's installations and, from the Hugging Face cache that other
programs share, the files no other installed model uses; it refuses while the model
is served.

Allow about 21 GB for Qwen3.8-27B in 4 bits, 24 GB for Qwen3.6-35B-A3B, and 37 GB
for `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`, drafts included. The files lie in the
Hugging Face cache; Splash keeps no other copy of the weights, and
`brew upgrade splash` keeps the models.

### Revisions

Each start asks the Hub, for at most 5 seconds, whether the model or its draft has
a new commit on its default branch, or on the branch or tag `--revision` or
`--draft-revision` names. It downloads only what changed and then frees the old
commit's files, but leaves a model that another program had downloaded whole.

- To stay on one commit, pass its 40-digit hash as `--revision`. The model and the
  draft installed with it then never move. A 40-digit `--draft-revision` fixes the
  draft alone.
- `--offline`, or `HF_HUB_OFFLINE=1`, never asks the Hub.
- When the Hub does not answer or a new commit cannot be installed, the installed
  model starts, and a line says why. Without the Hub, Splash also repairs a
  damaged installation from the files it downloaded before.
- An older `--revision` downloads its files again.
- `--draft-revision` cannot be combined with `--model-dir` or a local
  `--draft-model` folder. Each `--draft-revision` is an installation of its own.
- A text-only installation whose model has since gained vision support asks the
  Hub for it even at a fixed commit, until it has it ([vision](models.md#vision)).

Splash marks the commits it installs in the Hugging Face cache (`refs/splash`), so
pruning that cache keeps them.

### Model cache

To download models to another disk, set the cache's place before serving:

```sh
HF_HUB_CACHE=/Volumes/Models/huggingface splash serve --model mlx-community/Qwen3.8-27B-4bit
```

`HF_HOME` moves the whole Hugging Face folder instead. Neither moves what is
already downloaded: installed models keep using their files where they are.

### Files Splash writes

| Path | Holds |
| --- | --- |
| `~/Library/Application Support/Splash` | The data directory: `models/` (links into the Hugging Face cache), `runtime/` (locks and [serve records](#serve-record)), `pin-owners/` (which installation uses which download) and `thinking.key`, which encrypts the reasoning that Messages hides and the persistent cache. A source checkout keeps the first two in `install/models` and `build/runtime`. |
| Hugging Face cache (`HF_HUB_CACHE`, by default `~/.cache/huggingface/hub`) | Models and drafts. |
| `~/Library/Caches/Splash/prefix-cache` (`--cache-dir`) | The [persistent cache](#persistent-cache), encrypted, with `--persistent-cache` only. |
| `$TMPDIR/splash-cache-*` | The [SSD cache](#ssd-cache) without `--persistent-cache`, encrypted, unlisted and gone when the engine exits. It follows `TMPDIR`, not `--cache-dir`. |
| Other files in `$TMPDIR` | The PDFs and videos of a request, the pages rendered from the PDFs and the frames of the videos, in plain text while the request uses them. They are then deleted; the drive can keep their blocks until it reuses them. |
| `splash-ane` in macOS's cache directory of your user (`getconf DARWIN_USER_CACHE_DIR`) | The Neural Engine's programs for your models, which can take a few GB, and what Splash measured of them on this Mac. You may delete it while no server runs; the next start makes and measures them again. |
| `~/Library/Logs/Splash/crash` | [Crash traces](internals.md#failures-and-crash-traces) in plain text, with `SPLASH_CRASH_TRACE=1` only. |
| Pi's `models.json` (`~/.pi/agent`, or `PI_CODING_AGENT_DIR`) and the Hermes profile (`~/.hermes/profiles/splash`, or `splash-<port>`) | The settings `splash pi` and `splash hermes` write ([agent launchers](#agent-launchers)). Agents keep their sessions in their own folders. |

`SPLASH_DATA_DIR` names another folder for `models/` and `thinking.key`, for every
command, the server and the [app](package.md#desktop-app). It must be an absolute
path (`~` is expanded); a relative one is refused. `runtime/` and `pin-owners/`
stay where they are.

You may rename the data directory: no model is downloaded again. Start a model
under the new name before you delete or update one from another data directory or
checkout, which could otherwise free the renamed one's files.

Deleting a model keeps files that a model of another data directory or checkout of
your account uses, and frees nothing while Splash cannot read one of those; the
app then says that it freed no space.

## API model aliases

`--served-model-name NAME`, repeatable, accepts another model name in requests.
Responses still report the real model ID, and `/v1/models` lists that first, with
each alias's `root` naming it:

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --served-model-name local-qwen
```

Some clients reject a response whose `model` is not the name they asked for. For
them add `--announce-served-name`: responses then report the first alias,
`/v1/models` lists it first, and `splash <client>` configures clients with it.
`/status` keeps the loaded model's ID.

An alias cannot contain whitespace, control characters, `\`, `%`, `?`, `#`, or
empty, `.` or `..` path segments.

## Default reasoning effort

Two options set how hard the model reasons where the request does not, or for
every request:

- `--default-reasoning-effort` (`SPLASH_DEFAULT_REASONING_EFFORT`) sets the effort
  of Chat and Responses requests that name none. A request's own effort wins.
  Messages requests are at `none` unless their `thinking` asks for reasoning.
- `--reasoning-effort` (`SPLASH_REASONING_EFFORT`) sets the effort of every Chat,
  Responses and Messages request, whatever it asks. Use it where a client asks for
  thinking itself, as coding agents do on every turn.

Both take `none` (or `off`), `minimal`, `low`, `medium`, `high`, `xhigh` and
`max`. A flag wins over its variable, and the two cannot be combined.

**What each model does.** The effort goes to the model's chat template. Where a
template does not know an effort, Splash serves another it knows, logs
`Reasoning effort · medium is served as high: …` once, and lists it in `/status`
as `reasoning_effort_aliases`.

| Model | Efforts | Default | At `none` |
| --- | --- | --- | --- |
| Qwen3.8 | `low`, `medium`, `xhigh` | `xhigh` | No reasoning |
| Qwen4 | `low`, `high`, `xhigh` | `high` | No reasoning |
| Qwen3.6 | On or off | On | No reasoning |
| Muse Glimmer 1.5 | `low`, `medium`, `high`, `xhigh` | `xhigh` | Reasons at `low` |
| Inkling 2 | All, told to the model as a level | 0.9 | Still reasons briefly |
| Flint | None | The model decides each turn | The model decides |
| Mistral 5 | `low`, `high`, `max` | `high` | Reasons at `low` |

Muse Glimmer's and Mistral 5's publishers give no way to turn the reasoning off,
so `none` and `enable_thinking: false` are served as `low`. A model that still
reasons at `none` needs room for it in the output limit, or a
[thinking budget](#thinking-token-budget), which can be 0; Mistral 5 then still opens
its reasoning for one token, as it does not answer without.

To turn thinking off for every request:

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --reasoning-effort none
```

`--reasoning-effort` says whether and how hard a request thinks, not for how long:
a [thinking token budget](#thinking-token-budget) still caps that. A model
that decides itself whether to reason takes no effort, so the server refuses to
start one, such as Flint, with the option; Inkling 2's and Muse Glimmer's
models take the effort their templates tell them.

`/v1/models` reports what efforts do under `reasoning`, which the chat page and
the app offer as a menu: `thinks`, whether a request without an effort reasons;
`efforts`, those besides `none` that make a difference (`low`, `medium` and
`xhigh` for Qwen3.8; `low`, `high` and
`xhigh` for Qwen4; none for Qwen3.6, whose template switches reasoning on and
off alike at every effort); `default`, the one of them a request without
an effort renders like, `--default-reasoning-effort` in place of the
template's; and `off`, whether the model has a `none` of its own, which Mistral 5
and Muse Glimmer have not. Where a request's effort decides nothing, as for Flint
or under `--reasoning-effort`, `thinks` is `null` and `efforts` empty; `/status`
then names the server's effort as `reasoning_effort`.

A Chat or Messages request can also send `chat_template_kwargs`, which outrank the
effort and Messages' `thinking`: `{"enable_thinking": false}` turns reasoning off,
`true` turns it on. Chat takes `enable_thinking` at the top level too; the two may
not differ. They cannot set what Splash passes itself, such as `tools`. Judgment
endpoints never think, and `/apply-template` uses the same defaults.

The console's `Started` line shows how a request reasons, as in `effort absent →
low · thinking on` or, under `--reasoning-effort none`, `effort high → none ·
thinking off`.

## Thinking token budget

A reasoning model can spend its whole output limit thinking and return no answer.
A thinking token budget caps the thinking: once a request has thought that many
tokens, Splash closes the thinking and the model answers with what is left of the
output limit.

```sh
splash serve --model mlx-community/Qwen3.8-27B-4bit --thinking-token-budget 12000 \
  --thinking-end-text $'\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n</think>'
```

- Chat Completions and Responses take `thinking_token_budget`: a number of tokens,
  0 for none, or `-1` for no cap. Absent or null, the server's applies.
- Messages caps `{"type": "enabled"}` thinking at its `budget_tokens`, at least
  1024; one at or above `max_tokens` sets no cap. Adaptive thinking takes the
  server's budget.
- `--thinking-token-budget N` (or `SPLASH_THINKING_TOKEN_BUDGET`) is the server's
  budget; unset, thinking has no cap. Text completions refuse a budget with 400.
- `--thinking-end-text TEXT` (or `SPLASH_THINKING_END_TEXT`) is the server's
  thinking end: text without the template's special tokens, then `</think>` as
  its own token, at most 64 tokens in all. For Mistral 5, Inkling 2 and Muse
  Glimmer, whose `[/THINK]`, `<|end_message|>` and `<|eom|>` close their thinking,
  the `</think>` stands for that close, so that one text ends every model's
  thinking, as the app passes it to each.
  The server checks the text with the model's tokenizer when it starts, and
  stops with an error on one that breaks these rules; a Mistral 5, Inkling 2, Flint
  or Muse Glimmer model the app starts leaves such a text out instead, with a
  warning line, and ends its thinking at its close, as the app passes its one text
  to every model. Unset, the thinking ends with the close the model's chat template
  writes.
  A sentence that turns to the answer, as above, helps a model that would go on
  planning in its answer.

A close of thinking the model repeats in its answer is dropped. The request's
`reasoning_tokens` can pass the budget: by a few tokens under a
[grammar](api.md#tool-calls), where thinking ends only between whole characters,
and by more where the model opens a tool call while it thinks. The engine takes any
`<tool_call>` token for the end of the thinking, and reasoning can go on past it.

A budget applies where generation starts in a thinking block, and where the
model opens its thinking itself, as Flint (`<think>`), Mistral 5 (`[THINK]`), Inkling 2
(`<|content_thinking|>`, after `<|message_model|>`) and Muse Glimmer (a
message's header, `<|start|>assistant to=self<|message|>`) do. Flint reasons
only where its output begins, and the budget caps that block. Inkling 2 and
Muse Glimmer may reason again after text, and the budget counts the thinking of
every block together; once it is spent, the model opens no other. Where the context leaves
less room than the output limit, thinking gets its share of that room and the
answer the rest: a budget of 24,576 under a limit of 32,768 with 20,000 tokens
left ends thinking at 15,000.

## Strict thinking

Qwen4-35B-A3B and Qwen3.8-Flash-Next sometimes end a turn inside their thinking,
more often deep in a long one: the reply is reasoning alone, with `finish_reason`
`stop`, no content and no tool call, and an agent takes its turn for finished.
`--strict-thinking` (or `SPLASH_STRICT_THINKING`) keeps the model going until it
closes its thinking or calls a tool:

- `off` (`0`, `false`), the default: requests end as the model ends them;
- `auto`: only in requests that offer tools, as an agent's turns do;
- `on` (`1`, `true`, or the flag alone): in every request.

Set an output limit or a [thinking budget](#thinking-token-budget) beside it: the
thinking may otherwise go on to the end of the context. In the Mac app, open
**Advanced → API Settings → Prevent early stop during thinking** and choose
**Off**, **When Tools Are Available** (`auto`) or **Always** (`on`).

Output under a [grammar](api.md#tool-calls), such as a required or strict tool or
a response format, never ends inside thinking anyway. A request that starts
outside thinking or ignores its stop tokens, selects as without it, as does
every request of Mistral 5, Inkling 2, Flint and Muse Glimmer, whose models open
their own reasoning. A step of speculative decoding keeps no token past the close,
whose next tokens are selected again.

`/status` reports under `strict_thinking` the mode, the `requests` it held and
those the output limit ended while they still thought
(`thinking_open_at_length`); the console marks both.

## Agent launchers

`splash claude`, `opencode`, `codex`, `hermes` and `pi` start an installed coding
agent on the running server and pass their arguments on, as in
`splash codex resume --last` or `splash hermes chat -q "Hello"`. Only `--port PORT`
(or `SPLASH_PORT`) is Splash's; an agent's own `--port` goes after `--`:
`splash opencode --port 8001 -- --port 4096`.

They reach the server at `http://127.0.0.1:PORT`, so it must listen on loopback, as
the default `--host` and `0.0.0.0` do. Where none answers, the refusal names the
server that holds the port, its address and its phase. Where the server requires a
key, set `SPLASH_API_KEY` to it in the shell you start them from. They never send
the key through a proxy that `http_proxy`, `https_proxy` or `all_proxy` names; a
proxy set only in macOS's settings follows those settings' exceptions.

**Claude Code** starts in its default permission mode; `splash claude
--permission-mode auto` selects auto mode, in which the served model also judges
each action. That works with Claude Code 2.1.278 and later, and with 2.1.236;
2.1.269 and 2.1.277 deny the calls. Raise its output limit with
`CLAUDE_CODE_MAX_OUTPUT_TOKENS`. With `--print --resume` it puts a new `git status`
near the head of its prompt, so the server reads the whole conversation again.

**Codex** gets the server's context, but holds a model its catalog does not list to
272,000 tokens (0.153 to 0.179) and compacts at 244,800
([openai/codex#69856](https://github.com/openai/codex/issues/69856)). To use more,
pass a catalog of your own, `splash codex -c
'model_catalog_json="/path/to/catalog.json"'`. `slug` is the model ID `/v1/models`
reports, and `base_instructions` replaces Codex's own instructions:

```json
{"models": [{
  "slug": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
  "display_name": "Qwen4-35B-A3B",
  "base_instructions": "You are a coding agent in the Codex CLI. ...",
  "context_window": 1048576,
  "max_context_window": 1048576,
  "supported_reasoning_levels": [],
  "shell_type": "unified_exec",
  "visibility": "none",
  "supported_in_api": true,
  "priority": 99,
  "support_verbosity": false,
  "truncation_policy": {"mode": "bytes", "limit": 10000},
  "experimental_supported_tools": []
}]}
```

From a context of 200,000 tokens, `splash codex` has the server compact a session
(`compaction_trigger`, [Responses](api.md#request-fields)), which reuses the cache
instead of reading the whole conversation again. Such a session can be resumed
only on Splash 1.9.2 or later, and Codex's `compact_prompt` does not apply to it.
`splash codex -c 'model_providers.splash.capabilities={}'` returns to Codex's
default.

**Pi** gets a `splash` provider in its `models.json` (`splash-<port>` for another
port); other providers, settings and sessions stay. Splash refuses a file with
comments or trailing commas, which it could not keep.

**Hermes** runs in a profile of its own, `splash` (`splash-<port>`), under
`~/.hermes` or the root `HERMES_HOME` belongs to. Splash changes only that
profile's model settings; comments in its `config.yaml` are lost.

OpenCode, Pi and Hermes ask for at most 32K tokens a response, OpenCode and Hermes
for a quarter of a context under 128K; Hermes 2026.9.7 and later ignore that.
With `SPLASH_API_KEY` set, Pi's and Hermes's files name the variable instead of
the key, so an agent you start without `splash` needs it in its shell.

## Upgrading from earlier versions

The first start after an update takes longer: macOS compiles the GPU kernels
again, and the Neural Engine's share of the work is measured again. It took
up to three minutes on an M6 and about 40 s on an M5 Max.

**To 1.9.3.**

- Every [persistent cache](#persistent-cache) starts empty once, as it is now
  encrypted. The first model you start deletes the old, unencrypted ones in the
  default folder and in the one that `--cache-dir` names. If you kept one in another
  folder, delete it yourself. Deleting does not erase a drive: a Time Machine
  snapshot can keep the files for about a day, an unencrypted external drive the
  blocks until it reuses them.
- The log's lines start with the date, not the time alone.
- Answers can differ slightly from 1.9.2's, also at temperature 0 and with a `seed`.
- `--queue-size` takes at most 3,000; a start with more is refused.

**Back to 1.9.2.** It starts with an empty cache, writes it unencrypted, and cannot
read the encrypted one, which it deletes after 14 days. Mistral 5 Nano does not load
there, and a Qwen model with a Q8_0 projector only with `--language-only`.

**To 1.9.2.**

- The first start with a LoRA adapter or a local draft prepares the model again,
  without a download.
- Every [persistent cache](#persistent-cache) starts empty once.
- A sampled request with a `seed` gives other text than under 1.9.1.
- A start checks for free memory more strictly, so one that 1.9.1 let through can
  be refused.

**Back to 1.9.1.** It neither reads nor removes the `splash-replies` files, in which
1.9.2 keeps recent replies unencrypted. Stop the server and delete them, here in the
default folder:

```sh
find ~/Library/Caches/Splash/prefix-cache -name splash-replies -delete
```

A model whose vision tower 1.9.2 added is then installed again as text, a Qwen
model only with `--language-only` ([vision](models.md#vision)). A session that
`splash codex` compacted through the server cannot be resumed there
([agent launchers](#agent-launchers)).

**From before 1.2.0.** Splash gave Hermes a home of its own: `hermes` in
`~/Library/Application Support/Splash/runtime`, or in a checkout's
`install/agents` (earlier `install/profiles` or `build/runtime`), and
`ports/<port>/hermes` there for another port. An upgrade leaves these homes and
their sessions in place, and Splash no longer uses them. While one exists, run
`hermes pm install` once in a normal shell: it installs Hermes's tools under
`~/.hermes/tools` and points the `hermes` and `hermes-acp` launchers in
`~/.hermes/hermes-agent/.hermes/bin` at them. Once those launchers name no old
root, or do not exist, delete the old homes with the sessions in them, and the
files Hermes added to a checkout's `install/`, which `git status` lists as
untracked.

**From 1.1.** `~/Library/Caches/Splash/weights` (or the directory
`SPLASH_WEIGHT_CACHE` named) held prepared copies of the weights. Nothing reads
them now; delete them.
