# Validate

```sh
make check
make install test-real test-http-real MODEL=mlx-community/Qwen3.8-27B-4bit
```

`make check` needs no model weights, but a Mac that Splash supports, as it runs the
Metal tests. Its parts:

| Target | Runs |
| --- | --- |
| `check-native-cpu` | Builds production and runs the native CPU tests, without a GPU |
| `check-native-metal` | The kernel tests under shader validation, then `test-sanitizers-metal` |
| `check-native-build` | Builds every native test, benchmark and tool, and checks the compiled kernels (`make kernel-memory-check`) |
| `check-app` | The desktop app's tests, one at a time (`swift test --package-path app --no-parallel`) |
| Source and Python checks | `make architecture-check` among them, which also keeps Hugging Face tokens out of the CI workflows |

`make test-sanitizers` runs the control plane's CPU tests under AddressSanitizer
with UndefinedBehavior and under ThreadSanitizer; `make test-sanitizers-metal` the
Metal backend's behaviour tests and the components that host steps share with the
SSD readers, under ThreadSanitizer. Hosted CI runs all of this but the Metal tests,
which the release gate runs on Macs of its own with the [release
check](#release-check).

**Shader validation.** Run these tests one at a time: Metal work beside them can
corrupt int8 sums under validation. `MTL_SHADER_VALIDATION_GLOBAL_MEMORY=0` can
hide writes between the partitions of a split projection. On macOS 27.3 validation
cannot compile some kernels ("expression could not be resolved to a constant at
device compile time"); run the tests there with `METAL_TEST_ENV=`. Without
validation `check-native-metal` runs once more what validation changes: the memory
audits (`runtime-resources`, `pressure-serving`), the Neural Engine's checks
(`ane-ffn`, `ane-program-faults`), `relative-attention`, and the bitwise sections of
`gguf-projection` (`GGUF_PROJECTION_ONLY=unjudged`), `dense-linear`, `lora-peft`,
`paged-attention-plan`, `qwen4-kernels`, `inkling2-target`, `muse-glimmer-target`,
`nemochonk-target` and `convolution-mix-kernels`.

**Kernel memory.** One threadgroup sees what another of its dispatch wrote only
through `coherent(device)` pointers. A GPU of one die hides the fault, an M3 Ultra
does not (#96, #1201), so `dev/tools/check_kernel_memory.py` lists the memory that
kernels read and write plainly, with the reason. It cannot see two arguments bound
to the same memory: do not bind any that the kernel writes through another.

Native tests are in `dev/tests/engine`, the app's in `app/Tests`, Python tests in
`dev/tests/server`, `dev/tests/install` and `dev/tests/tools`.

## Real models

These targets use an installation in this checkout's `install/models`: run
`make install` with the same options first, or in the same command. `MODEL` is what
`splash serve --model` takes; `REVISION`, `DRAFT_MODEL`, `DRAFT_REVISION` and
`LANGUAGE_ONLY=1` are its options of those names.

| Target | Runs |
| --- | --- |
| `test-real` | `test-vision-real`, then the runtime oracle, which compares the engine's ways of computing one result: on the GPU alone, with bf16 states and two staging buffers, with 32K tokens of spilled KV, batched on `ORACLE_LANES` lanes (8, up to 64), and rows beside other rows (`--siblings-only`). `ORACLE_ARGS`, such as `ORACLE_ARGS="--kv-format bf16"`, is added to each and replaces its own options |
| `test-vision-real` | Image and video embeddings against the family's FP32 references, with and without shader validation. Skipped for a text-only installation and for a tower in MLX's affine formats |
| `test-http-real` | The HTTP frontend on a server of its own (`dev/tests/smoke_real.py`). `HTTP_SMOKE_ARGS="--verify-rows all"` adds the greedy comparisons; `HTTP_SMOKE_ARGS="--persistent-cache --max-cache-disk 8G"` checks a restart with the [persistent cache](server.md#persistent-cache) instead, and that its files hold nothing of the conversation in plain text |
| `test-agent-real` | The five agents through `splash serve` (`dev/tests/agent_real.py`), `AGENT_SCENARIO` `complete` (default) or `smoke` |
| `test-release-real` | The HTTP smoke and all five agents on one server |
| `test-performance-real` | The native decode, partial-prefix and short-prompt benchmark, or with `BASELINE` its comparison with that build ([local benchmarks](#local-benchmarks)) |
| `test-pressure-real` | The [serving benchmark](#serving-benchmark)'s churn for `PRESSURE_MINUTES` (5) under `PRESSURE_ARGS` (`--max-memory 18G`), which must make the model stream its experts, checked on G4, G8, G9, Store, Churn and First token |
| `verify-models` | The installer's restarts without the Hub, `verify --full`, and the digests of the weight images (`WEIGHT_DIGESTS_ARGS`, [release check](#release-check)) |
| `release-check` | One model on this Mac ([release check](#release-check)) |

The CPU lookup test covers the history window ramp, block boundaries,
cooldown and interruptions. In a served test compare the same complete edit
and a fresh request with the switch off and on. Check `model_timing.burst`
before and after each. A large planned window alone does not show how many
proposals matched.

For lookup-only verification on a prepared target with its draft, run
`build/engine-tests/model-runtime-oracle build/splash.metallib MODEL_ROOT --burst-only`.
It compares accepted and rejected blocks with a control that runs the draft
and verifies the same 16 rows. It checks subsequent drafting, rejection
backoff and sampled target draws. Differences across verification shapes
are diagnostic. Add `--burst-cross-schedule-bit-equality` to also require
the same output tokens across schedules.

On a 24 GB Mac, `test-agent-real` stops a client's workflow at macOS's warning
memory pressure, which the smaller GGUF variants such a Mac uses can reach under
an agent's load; `SPLASH_TEST_PRESSURE_STOP=4` stops only at critical pressure,
to observe how the engine sheds its cache. The runtime oracle in `test-real` has
no production memory guard: the weights must fit in what macOS has available
above its reserve. When they do not, it measures again every second for up to 30
s before it stops, as a start waits for memory macOS refuses it: macOS can
return the memory of a process that has just exited a moment later (on a 36 GB
M5 Max, a server engine's memory came back within a second of its exit).
`decode-profile`, `teacher-logits` and `weight-digests` keep a start's guard for
their whole run (`tools::loadModel`): they stop where macOS is short of memory.
Once it has loaded, its checks can neither wait for memory nor yield it, so the
governor a start builds admits all the runtime then allocates, its arenas and
the lanes, KV and cached states of the requests the oracle runs together, as
memory a request in service needs: only the memory plan's budget and macOS's
critical pressure refuse it, and the run stops at critical pressure, naming what
it asked for. Production grants that only to its start, a request it serves
alone and the KV of the requests it serves; a start beside a resident request,
and the cache, are held to the spare reserve, the 1 GiB margin above it and
macOS's warning. A Neural Engine split leaves the plan room for what the checks
hold at once (every lane's state, six cached states and the oracle's KV pages),
as a start's split leaves `--max-context`, so the oracle's split may take fewer
of the Neural Engine's units than a server's does. With only desktop
applications open, a 24 GB Mac runs it for those variants. A refusal of the
budget fails its check with its cause, the bytes asked for and the governor's
limit and charge. A block-sparse target's spill check counts what it allocates
at most before its first prompt, and where the budget leaves less room, stops
there, naming both, an `--expert-memory` that fits where that store still loads,
and a `--spill-tokens` that fits for the oracle's command run by hand:
`ORACLE_ARGS` reaches every run of `test-real`, and a `--spill-tokens` there
replaces the first, second and fourth runs' default prompts and the third's 32K.
Beside the weights, Qwen3.8-Flash-Next's default checks hold up to 4.3 GB and
its 32K check about 5.9 GB. On the 24 GB M6 a check's need as the oracle names
it (up to 1866 MiB by default, 3382 MiB at 32K) and the expert store together
fit in about 10440 MiB on a text installation and 9580 MiB on one that serves
vision, so every run takes `ORACLE_ARGS="--expert-memory 6656M --ple-memory
237M"`, or `"--expert-memory 5632M --ple-memory 237M"` where the installation
serves vision, whose default checks alone fit only up to about `7700M` of
experts. Unlike `splash serve`, which streams the PLE table unless `--ple-memory
off`, the oracle loads it whole unless `--ple-memory` streams it, and its
weights then need 37555 MiB, which it refuses at once on the M6; `237M`, with
which the 32K check passed, is a little more than the 227 MiB that `splash
serve` gives the table's row cache there.
Qwen4-35B-A3B's UD-Q4_K_M target is 33555 MiB of GGUF, of which its PLE table is
10986 MiB and its routed experts 19233 MiB. `splash serve` leaves the table on
the SSD behind a row cache of 2097152 rows in about 191 MiB (`--ple-memory`
auto), but the oracle would load it whole, so every run takes
`ORACLE_ARGS="--ple-memory 198M"`, and, on a Mac whose memory does not hold the
experts beside the other 3336 MiB of weights and a check's need (any 24 GB Mac),
the `--expert-memory` that the spill check names as well.

`benchmark-backend` and `benchmark-decode-profile` take `MODEL` the same way. The
models we run them with, one per format: `mlx-community/Qwen3.8-27B-4bit`,
`unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`, `mlx-community/Qwen3.6-35B-A3B-4bit` and
`unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M`.

**Agents.** Each agent also fixes a seeded bug in a project of its own
(`dev/tests/fixtures/agent_bugfix/project`): it passes when it ran the tests,
changed `shop/money.py` alone by at most 6 lines, and the tests pass. A phase that
completed two or more requests and reused nothing from the cache fails. Hermes runs
in a profile of its own, `splash-test-<id>`, which moves into the results. A failure
prints what `/status` counted meanwhile, which tells an engine fault from the
model's answer. On a 24 GB Mac an agent's run stops at macOS's memory warning;
`SPLASH_TEST_PRESSURE_STOP=4` stops it only at critical pressure.

**The oracle's memory.** The oracle has no serving memory guard: the weights must fit
in what macOS has available, for which it waits up to 30 s, and it stops at
critical pressure or past the plan's budget, naming what it asked for. Unlike
`splash serve` it loads the PLE table whole unless `--ple-memory` streams it. On a
24 GB M6 every run takes

| Model | `ORACLE_ARGS` |
| --- | --- |
| Qwen3.8-Flash-Next, text only | `"--expert-memory 6656M --ple-memory 237M"` |
| Qwen3.8-Flash-Next with vision | `"--expert-memory 5632M --ple-memory 237M"` |
| Qwen4-35B-A3B UD-Q4_K_M | `"--ple-memory 198M"`, and the `--expert-memory` its spill check names |

A spill check that needs more room stops and names an `--expert-memory` and a
`--spill-tokens` that fit; `--spill-tokens` in `ORACLE_ARGS` replaces the size in
every run.

**Spilled KV.** The engine's `--kv-spill always`, which `splash serve` never passes,
keeps every request's KV on the [SSD](server.md#kv-on-the-ssd). The outputs of
`build/splash serve-native` with it and without it must match bit for bit.

Compare performance on the same idle Mac with the same model and workload. Keep
reports, profiles, local paths and notes out of the source tree and commits.

## Release check

A release is checked once per source identity, then per Apple GPU family (an M3,
an M5 and, by hand until a runner has one, an M6) against `BASELINE`: a checkout
whose `build/` holds the previous release's `splash`, `splash.metallib`,
`engine-tests/backend-benchmark` and `engine-tests/weight-digests`. Where that
release does not load the model, take another build that does. From a clean
checkout:

```sh
make check test-sanitizers                      # once, model-free, on one Mac
make check-native-metal                         # on the other Mac
make install release-check MODEL=mlx-community/Qwen3.8-27B-4bit REVISION=<commit> BASELINE=../splash-baseline
make install release-check MODEL=unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M LANGUAGE_ONLY=1 REVISION=<commit> BASELINE=...
make install release-check MODEL=mlx-community/Qwen3.6-35B-A3B-4bit REVISION=<commit> BASELINE=...
make install release-check MODEL=unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M REVISION=<commit> BASELINE=...
make install test-pressure-real MODEL=unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M REVISION=<commit> PRESSURE_ARGS="--max-memory 18G"
make install verify-models MODEL=mlx-community/Qwen3.6-35B-A3B-4bit
make test-agent-real MODEL=mlx-community/Qwen3.6-35B-A3B-4bit REVISION=<commit> AGENT_SCENARIO=smoke AGENT_CLIENTS=...
```

Pin each model to one commit, the same on every Mac. Without a Hub token for a
private draft, set `DRAFT_MODEL` to a local copy. Per model, `release-check` runs

- `test-real`;
- `verify-models`: three restarts of the installer, offline, with the Hub
  unreachable (`HF_ENDPOINT=http://127.0.0.1:9`) and with an empty `HF_HUB_CACHE`,
  each of which must start the same model within 10 s, download nothing and name
  the Hub's reason; then the size and SHA-256 of every weight image, in
  `weights.json`;
- `test-http-real` on the default verify rows, so without the greedy comparisons;
- `test-http-real` with a persistent cache, whose next turn must come from disk,
  and once more with `--cached-states exact` for `EXACT_STATES_MODEL`
  (Qwen3.8-27B MLX 4-bit);
- `test-performance-real` against `BASELINE` in ABBA order.

The comparison passes when

- outputs, acceptance and the bytes of the weight images are identical.
  `EXPECT_OUTPUT_CHANGE=1` allows other outputs with acceptance within 0.02,
  `EXPECT_IMAGE_CHANGE=1` other images;
- decode, prefill and first-token times are at most 2% worse, or twice the run's
  own spread if that is more; a spread above 5% is inconclusive;
- the memory plan holds at least the baseline's context, without the Neural Engine
  split.

All rounds run the same Neural Engine share, which a start before them measures;
`ANE_FFN_SHARE=SHARE` sets another (0: the GPU alone).

Where a Mac cannot hold a model's weight images, as with Qwen3.8-Flash-Next,
`WEIGHT_DIGESTS_ARGS="--expert-memory 7G --ple-memory 2G"` streams its experts and
PLE table, whose bytes `verify --full` then covers and the digests do not. Give the
HTTP smoke `--expert-memory` in `HTTP_SMOKE_ARGS`.

Results go to `build/release/<owner>--<repo>[--VARIANT]/`. Each model's
`weights.json` must be the same on every Mac. Run the unpinned `verify-models` while
the default branch still names the pinned commit. Split the five agents between the
Macs, and run `AGENT_SCENARIO=complete` for one model when their integration
changed. Expect 1.5 hours on an M5 Pro and 2.5 on an M3 Max. A laptop may cap its
GPU power and so make a comparison inconclusive: run `make test-performance-real`
for that model again once it has cooled.

`.venv/bin/python dev/tools/kernel_identity.py BASELINE/build build` lists the decode
kernels whose code differs from the baseline's (`--match` for others). It says where
to look, not whether a release passes.

**Versions.** When the frames between server and engine changed since the last
release, raise `kProtocolVersion` (`runtime/engine/Protocol.hpp`) and
`PROTOCOL_VERSION` (`server/protocol.py`) together. When a field of the engine's
status was removed or changed its meaning, raise `kStatusSchemaVersion` and
`STATUS_SCHEMA_VERSION`. An added field keeps the version.

## Local benchmarks

From a source checkout with the model installed:

```sh
make test-performance-real MODEL=mlx-community/Qwen3.8-27B-4bit
make test-performance-real MODEL=mlx-community/Qwen3.8-27B-4bit BASELINE=/path/to/baseline
```

The first measures this build: decoding 1 to 4 requests, a request with a cached
prefix of 14,096 tokens and cold short prompts, three samples each, in
`build/release/<owner>--<repo>[--VARIANT]/backend-benchmark.json`. The second
compares it with another build, as the [release check](#release-check) does, in
`backend-regression.json`. `make benchmark-backend MODEL=...` adds contexts from 2K
to 128K. Its cache checks fail where other programs leave too little memory.
`backend-benchmark` also takes `--context-lengths`, `--lanes N` and
`--short-idle SECONDS`, a pause before each short prompt. None of them compares
engines or judges a model's answers.

**A change that moves outputs** is measured by its next-token distributions:

```sh
build/engine-tests/backend-benchmark build/splash.metallib "$MODEL_ROOT" --scenario logits --logits /tmp/base
build/engine-tests/backend-benchmark build/splash.metallib "$MODEL_ROOT" --scenario logits --logits /tmp/b4 --logits-from /tmp/base --logits-width 4
.venv/bin/python -m dev.benchmarks.logit_compare /tmp/base /tmp/b4
```

`logit_compare` gives top-1 agreement, mean and p99 KL and the change of NLL, and
fails past `--min-top1`, `--max-mean-kl` and `--max-p99-kl`. The second line reads
four prefixes at a time and so shows a build's own noise. A dump is
`sequences.txt`, `records.txt` and `logits.f32` (fp32, little-endian), so another
engine's logits compare the same way.

**One step in detail.** `decode-profile --dispatch-list FILE` writes the dispatches of
the profiled cycles with their GPU time. With `--verify-rows all` two builds take the
same steps, cycle by cycle; `--step-rows T` gives every step T rows.

**Against another engine's numerics.** `make teacher-logits MODEL=...
TEACHER_LOGITS_ARGS='TOKENS OUTPUT --window END:ROWS ...'` writes the logits of the
true next tokens for the uint32 token IDs in `TOKENS`. `END` is the index of the last
token to predict and `ROWS` a multiple of 8 below it: `--window 32:8` needs 33 IDs,
reads the first 24 and writes nine rows, for the tokens 24 to 32, to
`OUTPUT-32.f32`. It also takes `--kv-format`, `--state-format`, `--activations`,
`--weights`, `--expert-memory` and `--ple-memory`, and

- `--captures yes`: the rows of the layers the draft reads
  (`OUTPUT-END.captures.f32`, one row a position);
- `--draft yes`: the draft's candidates, scores and edges at the window's first
  decode cycle (`OUTPUT-END.draft.json`);
- `--captured-rows FILE`: rows the draft reads in place of the target's, laid out as
  `--captures yes` writes them, each a bf16 value.

A reference's residuals compare with the captures
(`dev/tools/flint_reference.py` writes Flint's,
`dev/tools/inkling2_reference.py` Inkling 2's and
`dev/tools/muse_glimmer_reference.py` Muse Glimmer's, `residuals.npy`, and
`dev/tools/nemochonk_reference.py` Mistral 5's, each block's `mixer_input`): a draft of
the layers to compare, such as a test draft whose `fc` reads them, makes them
its captures.

**References.** `python dev/tools/muse_glimmer_reference.py MODEL TOKENS OUT_DIR` runs
Muse Glimmer in numpy fp32 from a GGUF or a checkpoint: `logits.npy`,
`residuals.npy` for `--residual-layers`, and with `--records` files for
`logit_compare`. `--draft DIR --draft-anchors POSITIONS` runs its draft too
(`draft.json`), on the reference's rows or, with `--draft-context FILE`, the
engine's; `--draft-rows` sets the block's rows (8; one lane on an M5 drafts 16).
`python -m dev.tools.draft_golden METALLIB MODEL_ROOT GOLDEN_DIR WORK_DIR` grades an
installed draft against a reference's golden vectors.

## Speed against other engines

`dev/benchmarks/speed.py` times any server that streams an OpenAI-compatible
`/v1/chat/completions`, so Splash and other engines are measured the same way. It
needs Python 3.9 and no packages; outside a checkout, copy
`dev/benchmarks/speed_prompts.json` with it. With a server running:

```sh
python3 dev/benchmarks/speed.py --engine splash http://127.0.0.1:8000/v1 --out splash.json
```

After two short warm-up requests it measures two cases, greedy and without
reasoning:

- `short`: 16 coding prompts of SPEED-Bench, one at a time, up to 1,024 tokens each;
  `--concurrency 1,4` also sends four at a time;
- `long`: a prompt of about 32K tokens (`--long-tokens`), three times, each under a
  new tag so that no cache holds it, and each then sent again (`long replay`).

It prints the median time to the first token, the prompt's tokens over that time,
and the tokens written after the first over the time they took, with a standard
error. Take a difference under two standard errors for noise. Counts marked `~` are
of streamed chunks, from a server that sends no usage. `--temperature`, `--top-p`,
`--thinking on|server` and `--extra-body` change the requests. A second run against
the same server finds the short prompts cached: `--nonce SEED` gives it other tags.

To compare engines, use one Mac, plugged in and idle, one engine at a time, and the
same model file and options. Then print the runs as one table, which notes where
their Macs, settings or prompts differ:

```sh
python3 dev/benchmarks/speed.py --report splash.json llama.json
```

Give each engine a label and its URL, and its model's name where it lists several:
`--engine llama.cpp http://127.0.0.1:8080/v1` for `llama-server -m MODEL.gguf --jinja
--port 8080`. LM Studio uses port 1234, Ollama 11434, oMLX 8000. An engine that
queues requests past its parallel slots needs as many slots as you send
(llama-server's `-np`). One that reasoned all the same is named: Ollama takes
`--extra-body '{"reasoning_effort": "none"}'`.

## Serving benchmark

`dev/benchmarks/serving` measures a server under concurrent requests and compares
builds of different trees on one Mac. Each run starts the tree's own server, and the
client times what a user sees.

```sh
.venv/bin/python -m dev.benchmarks.serving.run --tree TREE --machine m6 \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 --revision <commit> \
  --draft-model DRAFT --scenario churn --order 2,0,1 --minutes 15 --label LABEL --out RESULTS
```

| Scenario | Requests |
| --- | --- |
| `churn` | Three clients for `--minutes`, each writing 1,500 tokens on prompts that grow every round from about 16K tokens (`CHURN_BASE`, `CHURN_STEP`), every fourth resending its conversation; `--order` fixes who starts first |
| `ttft` | For each N of `--n`, on a fresh server: N conversations with an 8K prefix cached send about 300 new tokens at once, `--rounds` times |
| `serve1` | One cold prompt at a time, of `--sizes` (300, 2K and 14K) |
| `warm` | For each depth of `--sizes`, a cached prefix, then 2 discarded and 8 measured suffixes of about 300 tokens; `--trial` picks the texts |
| `agent` | `--conversations` (4) tool loops of `--turns` (12), all sending at once, each adding the model's reply and a result of `--turn-tokens` (1,000); `--gap` (0.5 s) between turns |
| `edit` | `--conversations` (2) chats of `--turns` (8), `--gap` (8 s) apart; then earlier turns are sent again (`regenerate`), changed (`edit`), gone on from (`follow`) and the original resumed (`return`) |
| `drift` | One chat of `--turns` (300) short greedy turns; every 10th is also computed fresh and the two replies compared |
| `load` | For each N of `--n`, on a fresh server: N clients for `--minutes`, of every five two agent sessions, two short chats and one with cold prompts of 16K; 5% give up. `--mix decode` makes every client write long answers, `--no-max-tokens` leaves the limit out |

A request the client gets no whole answer to within `--request-seconds` counts as
the server's failure.

### Mixed traffic: `load`

`load` measures what users see under mixed traffic. Give the server a `--queue-size`
of at least the largest N, such as `--server-args '--queue-size 64'`, so that you
measure queueing and not refusals. `run.py` installs the model `--language-only`,
whose memory a text load needs, unless given `--no-language-only`; a `--model-root`
must be such an installation too.

The summary, in `LABEL.out` and from `check.py run`, gives for each N: the requests by
outcome; the time to the first token, queueing, time per token and pauses at p50, p95
and p99, for each kind of client; tokens read and written; memory, cache and
scheduler values; the load in twelve windows; and the recovery: how long the server
took to go idle, what memory it kept (`retained`, `idle_pool`, `leaks`), and two
bursts of short prompts after it (`bursts`: `trimmed`, `warm`). `--release` also
releases the memory and says what came back.

`--soak` makes a long load run judge its own drift, under options that keep it short
of memory, such as `--n 64 --minutes 240 --soak --server-args '--queue-size 64
--max-memory SIZE'`.

### Rounded states: `drift`

`drift` shows whether rounding a conversation's cached state builds up over hundreds
of turns. `check.py run` gives how much of the replies the restored and the fresh run
share, over the first third of the comparisons and the last. Run it with
`--verify-rows all`, and once more with `--cached-states exact`, and compare the last
thirds: even an exact restore does not agree with a fresh run on every token.

### SSD writes: `agent` and `edit`

`agent` and `edit` measure what the SSD cache writes for the prefixes requests reuse:
bytes per request and per 1,000 prompt tokens, by cause, the share of prompts the
cache held, and first tokens for each kind of turn. Run them with the cache options
to measure, such as `--server-args '--persistent-cache --cache-dir DIR'`, and a
`--max-memory` low enough that the cache must give something up. A temporary cache
copies a point 10 s after it was made, so there `--gap` decides what is written. The
run ends once nothing was written for 15 s.

### A run and its files

`run.py` installs the model offline with the tree's own installer, or takes
`--model-root`; refuses a port that already answers; checks that the server it
measures is its own build; and stops it at the end. It writes `LABEL.events.jsonl`,
`LABEL.status.jsonl`, `LABEL.meta.json` (binary, build, model, times, and for a run
that failed whose failure it was), on the M5 Pro `LABEL.idle.jsonl`, and `LABEL.out`,
which ends in `DONE` only when all completed.

It refuses an output folder inside `~/.cache/huggingface` or an `install/models`, and
`--persistent-cache` without a `--cache-dir`: in the default folder a run would push
out your own caches.

### Judging runs

- `check.py run RESULTS LABEL [--minutes N] [--streamed] [--build BUILD_ID]` checks one
  run and exits 1 on a failure.
- `check.py compare A1 B1 B2 A2`, each `RESULTS/LABEL`, compares two builds in ABBA
  order by the release check's speed rule. Use the same machine, model, draft,
  server arguments and client settings, the same `--trial` for `warm` and `--order`
  for `churn`, and a quiet Mac: thermal pressure, a busy GPU, use of the Mac or
  another program at 24% CPU or more fail it.
- `check.py scorecard BASELINE RUN [RUN ...]` puts `load` runs beside a baseline in a
  table. Nothing passes or fails; runs of other work than the baseline's are refused.

A run is invalid, and to be repeated, when it did not end in `DONE` for a reason other
than the server's, served another build than `--build`, did not stream its experts
under `--streamed`, or lacks token counts the check needs.

| Gate | Scenarios | Rule |
| --- | --- | --- |
| G4 | `churn`, `load` | No pause between a request's tokens over 10 s, and for `churn` a p99 of at most 5 s; pauses past 2.5 s are listed. For `load` the p99 is noted beside a target, 1.15 times `--decode-gap` and a decode cycle, and fails nothing |
| G8 | All | No engine restart, failed or unanswered request, Metal failure or engine loop turn of 5 s or more, and every server stopped by SIGINT alone with exit 0 |
| G9 | `churn`, `load` | The memory accounts add up in every sample, no request waits 30 s for memory while nothing ahead of it works, nothing is owed at the end, and `load` keeps no Metal memory that nothing holds (`retained`) |
| Conversation | `agent`, `edit`, `drift` | Each growing turn reuses at least 90% of the whole KV pages it shares with the turn before, and its first token comes within 10 s or three times the time to read what is new |
| Store | `churn` | Expert memory taken back within 60 s of its return is counted; two such within 60 s fail |
| Churn | `churn` | The run lasted `--minutes` and every client completed a request |
| Soak | `load --soak` | The last third of the load is at most 10% worse than the second: first tokens at p50 and p99, pauses at p99, memory outside Metal, tokens written |
| First token | `churn` | No answered request waited for its first token more than 1.5 times the time to read what the scheduler may put ahead of it |

A reply that comes back as other tokens than its text encodes to is counted as the
server counts it ([going on from a reply](api.md#going-on-from-a-reply)).

Copy a tree to another Mac by content (`rsync --checksum`): `git archive` leaves
`dev/tests` and `dev/benchmarks` out, and a copy that keeps old times leaves make
running stale binaries. For a gate, delete the test binary before you build it, and
record the commit, an empty `git status --porcelain`, the binary's SHA-256 and its
test count.
