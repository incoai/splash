# Validate

```sh
make check
make install test-real test-http-real MODEL=mlx-community/Qwen3.8-27B-4bit
```

`make check` needs no model weights, but it runs the Metal tests, so it needs a
Mac that Splash supports: it runs the source checks, `check-native-cpu`,
`check-native-metal`, `check-native-build`, the Python checks and `check-app`,
the desktop app's tests (`swift test --package-path app --no-parallel`), one
at a time, as a test that pumps the main thread holds every other main-actor
test and the app's own tasks until it returns. `make
check-native-cpu` builds production and runs native CPU tests without a GPU;
`make check-native-metal` requires a supported Metal device and runs the kernel
tests under shader validation, then `test-sanitizers-metal`. Without validation
it runs the Neural Engine split's checks (`ane-ffn` `split`, `faults` and
`program`, and `ane-program-faults`), the starts whose memory audit holds
Metal's own count to the backend's (`runtime-resources`, `pressure-serving`:
validation adds memory of its own there), `relative-attention` a second time,
and again what validation compiles to other values: the tests' bitwise sections,
the tiles whose values a validated run does not judge (`test::validationKeeps`),
alone (`gguf-projection` with `GGUF_PROJECTION_ONLY=unjudged`), in a vision
tower's projections (`dense-linear` `unjudged`) and under a LoRA adapter
(`lora-peft` `muse` and `formats`), and a prompt chunk's pairs of rows
(`paged-attention-plan` `16x2-sparse-int8`). The kernel tests include loading
small synthetic MLX, GGUF and vision sources and the GGUF kernels on synthetic
tensors.

Run shader validation tests one at a time with full validation enabled. On macOS
27.3 Metal's validation cannot compile some kernels ("expression could not be
resolved to a constant at device compile time"): run the kernel tests there with
`METAL_TEST_ENV=`.
Concurrent Metal work can corrupt int8 prefill and decode sums during
validation. Setting `MTL_SHADER_VALIDATION_GLOBAL_MEMORY=0` can hide writes
between partitions of a split projection.

Tests for [LoRA updates](internals.md#lora-updates) cover the standalone correction
(`lora-projection`), loading a PEFT adapter and checking the result against
a CPU reference (`lora-peft`), and shared expert updates (`gguf-moe`).
`ane-ffn` checks that an updated dense FFN stays on the GPU.

`make check-native-build` builds every native test, benchmark and tool and
runs none, then reads the compiled kernels (`make kernel-memory-check`). A
threadgroup sees what another one of its dispatch wrote only where both reach
the memory through `coherent(device)` pointers. A GPU of one die shows the write
without them, so no test on such a Mac finds the fault, and the two dies of an
M3 Ultra read what lay there before (#96, #1201).
`dev/tools/check_kernel_memory.py` lists the memory that kernels read and write
plainly, with the reason why no threadgroup hands anything over there. It does
not see two arguments of a dispatch, or two entries of its table of addresses,
that are bound to the same memory. Bind none to memory that the kernel writes
through another, unless the kernel does not use it.

Hosted CI runs the CPU checks and `check-native-build` in one job,
`check-app` in another and `test-sanitizers` in four beside them, a part
each (`test-sanitizers-asan`, `test-sanitizers-tsan`,
`test-sanitizers-engine-sim-tsan` and `test-sanitizers-cache-property-tsan`).
`make test-sanitizers` runs the control plane's CPU tests (`engine`,
`engine-sim`, `native-engine-loop`, the cache, protocol and transport tests
among them) under AddressSanitizer with UndefinedBehavior and under
ThreadSanitizer, built with them in `build/asan` and `build/tsan`.
`make test-sanitizers-metal` runs the Metal tests of the backend
(`metal-backend`'s `behaviour` tests: its host-step runner shares each
command's steps with the thread that encodes it) and of the
components whose host steps share their state with the engine thread and the
SSD readers (the hot block cache of spilled KV, the history stream and the
expert store) under ThreadSanitizer, built with it in `build/metal-tsan`;
only orders that lie inside Metal are suppressed
(`dev/tests/engine/metal_tsan_suppressions.txt`). `metal-backend`'s
`latency` tests, which bound the runner's times on the wall clock (the GPU's
resume after a step within 10 or 50 ms, the runner's pickup within 25 ms,
its stop within 0.5 s) that ThreadSanitizer's instrumentation lengthens, run
in `test-engine-metal` alone. `make architecture-check`, one of the source checks,
also fails when a workflow under `.github/workflows` names a Hugging Face token
(`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or a `secrets.HF_*` secret): CI installs
public models alone and never receives one.

The native tests are in `dev/tests/engine` and the desktop app's in
`app/Tests`; each Python test is in the directory of what it tests:
`dev/tests/server`, `dev/tests/install` (launcher, client configuration and
model installation) or `dev/tests/tools` (`dev/tools`, `dev/benchmarks`, the
Makefiles and the real-model harnesses).

The real-model targets run against an installation in this checkout's
`install/models`: run `make install` with the same options first, or in the
same command, as above. They take `MODEL` exactly as `splash serve --model`
does, and `REVISION`, `DRAFT_MODEL`, `DRAFT_REVISION` and `LANGUAGE_ONLY=1` as
its `--revision`, `--draft-model`, `--draft-revision` and `--language-only`:

| Target | Runs |
| --- | --- |
| `verify-models` | the installer's restarts without the Hub, `verify --full`, and the record of the weight images (`dev/tools/installer_restarts.py`, `weight-digests` with `WEIGHT_DIGESTS_ARGS` added, such as `WEIGHT_DIGESTS_ARGS="--expert-memory 7G --ple-memory 2G"` to stream the routed experts and the PLE table, [Release check](#release-check)) |
| `test-vision-real` | Checks image and video embeddings against the family's FP32 references, with and without Metal shader validation. Muse selects its INT4 or BF16 reference from the vision weights, independently of text quantization. A text-only installation skips this check, and so does one whose tower is in MLX's affine formats, which no reference is pinned for. |
| `test-real` | Runs `test-vision-real` and the native model runtime oracle, its three runs, a fourth on a runtime of `ORACLE_LANES` lanes (`--lanes`, eight by default; up to 64, such as `ORACLE_LANES=32`) and its sibling check on as many lanes, its widths up to 32, where a step holds a verify block a lane (`--siblings-only`, every expert tile on the staged tile: a branched lane's path against the same step with its tree's other rows replaced, a score lane's prompt beside other prompts, and where the target has them a command of several chunks against its chunks' commands, one whose first rows lead beside the PLE table's reads against its rounding, and the states captured inside commands), each with `ORACLE_ARGS` added (`ORACLE_ARGS="--kv-format bf16"`, `"--expert-memory 16G"` or `"--max-context 1010000"`); for a block-sparse target the spill checks of all but the sibling check take the default prompts, two staging buffers, and 32K tokens with the default window, sizes that a `--spill-tokens` in `ORACLE_ARGS` replaces in each (on a 24 GB Mac, `ORACLE_ARGS="--expert-memory 6656M --ple-memory 237M"`; below) |
| `test-http-real` | the HTTP frontend on an isolated server (`dev/tests/smoke_real.py`), whose greedy comparisons (a penalized greedy request repeats once its prompt is cached, `min_p` 1 answers as greedy) run where `/status` reports `verify_rows` `all`, which takes `HTTP_SMOKE_ARGS="--verify-rows all"`; where `/status` reports `reasoning_switch` `false` (Flint, Inkling 2), it gives each request whose answer it checks room for the model's reasoning and leaves out the thinking budget's check; with `HTTP_SMOKE_ARGS="--persistent-cache --max-cache-disk 8G"`, instead of that smoke, the [persistent cache](server.md#persistent-cache) across a restart in a fresh cache directory: a clean stop, a restart that takes the restore point back, and a next turn that restores the prompt from disk; `release-check` runs both |
| `test-agent-real` | the five official clients through `splash serve` (`dev/tests/agent_real.py`), in `AGENT_SCENARIO` `complete` (the default) or `smoke` |
| `test-release-real` | the HTTP smoke and all five clients on one `splash serve` |
| `test-performance-real` | the native decode, partial-prefix and short-prompt benchmark, or with `BASELINE` its ABBA comparison with that build, in which both builds' `weight-digests` take `WEIGHT_DIGESTS_ARGS` (`dev/benchmarks/backend_regression.py`) |
| `test-pressure-real` | the installation on this checkout's own server under `PRESSURE_ARGS` (default `--max-memory 18G`), which must make it stream its routed experts, with the [serving benchmark](#serving-benchmark)'s three churn clients for `PRESSURE_MINUTES` (default 5), checked on its own by [`check.py run`](#serving-benchmark) on G4, G8, G9, Store, Churn (its load window and every client served) and First token; results in `build/release/<model>/pressure` |
| `release-check` | one model on this Mac ([Release check](#release-check)) |

`test-agent-real` and `test-release-real` first run the tests
`dev/tests/install/test_clients.py` has of the installed OpenCode, Codex and Pi
among the selected clients, which need no model.

`test-agent-real` runs Hermes in a profile of its own in the developer's Hermes
root, `splash-test-<id>`, which moves into the run's folder under
`build/release` when Hermes finishes.

Each phase's record keeps what its requests reused of the cache (`reuse`).
Every request after a phase's first resends the conversation, so a phase that
completed two or more requests and reused no cached prompt token fails. Two
phases are exempt: the cancellation phase (`cancel`), and the reference wave
that compacts the conversation, whose summary request and the request after it
share only the system prompt and tools. Replay points of unfinished requests
evicted during a phase only print a warning.

In both scenarios each client also fixes a seeded bug, in a project and
session of its own (`bugfix`): the shop package of
`dev/tests/fixtures/agent_bugfix/project`, whose `money.to_cents` reads "8.5"
as 805 cents, so that three cart tests fail and the cause is found only by
running the tests and following the cart into `shop/money.py`. It passes when
the client ran the test command, changed `shop/money.py` alone by at most 6
lines, and the project's tests pass, as do amounts the tests do not use. Each
client tries once; a failure prints what the engine's `/status` says changed
over the fix (requests completed and failed, restarts, cached prompt tokens
reused, replay points lost), from which the reader tells an engine fault from
the model's answer.

`benchmark-backend` and `benchmark-decode-profile` take `MODEL` the same way.
The models they are run with, one per family and source format:

| Family | MLX | GGUF |
| --- | --- | --- |
| Qwen3.8-27B | `mlx-community/Qwen3.8-27B-4bit` | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` |
| Qwen3.6-35B-A3B | `mlx-community/Qwen3.6-35B-A3B-4bit` | `unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M` |

Both source formats load into the block layout of the GGUF projection and MoE
kernels, an MLX target in its MLX formats, a GGUF target in its GGUF ones.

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

The engine's `--kv-spill always`, which `splash serve` never passes, keeps
the KV of every request of a block-sparse target on the SSD cache
([KV on the SSD](server.md#kv-on-the-ssd)), so that a run of `build/splash
serve-native` with it compares spilled requests' outputs with those of a run
without it, which must match bit for bit.

Compare performance on the same idle Mac with the same model and workload.
Keep generated reports, profiles, local paths and experiment notes out of the
source tree and commits.

## Release check

A release is checked once per source identity, and then on each Apple GPU
family (an Apple9 M3, an Apple10 M5 and, by hand until a runner has one, an
Apple11 M6) against a retained baseline build,
`BASELINE`: a checkout whose `build/` holds `splash`, `splash.metallib`,
`engine-tests/backend-benchmark` and `engine-tests/weight-digests`.
`release-check` fails without it. The baseline must load the model: it is the previous release's
build when that loads the model. From a clean checkout:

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

Pin each upstream model to one commit, the same on both Macs. Without a Hub
token for a private draft repository, set `DRAFT_MODEL` to a local copy of the
draft's checkpoint ([Drafts](models.md#drafts)). The Metal suite depends on the GPU
family, so it runs once on each Mac: within `make check` on the first, alone on
the other. Per model, `release-check`:

- runs the runtime oracle and, when the installation serves vision, vision
  parity (`test-real`);
- restarts the installer offline, with the Hub unreachable
  (`HF_ENDPOINT=http://127.0.0.1:9`) and with an empty `HF_HUB_CACHE`: each
  restart must start the same assembly within 10 seconds, name the Hub's
  reason on one line when it asked the Hub ([Revisions](server.md#revisions)), and
  download nothing. It then hashes the
  sources and records in `weights.json` the component, size and SHA-256 of
  every weight image the installation loads (`verify-models`);
- runs the HTTP smoke, which for a text-only installation checks the 400s
  instead of images (`test-http-real`), on the default verify rows: it leaves
  out the greedy comparisons, which run only with
  `HTTP_SMOKE_ARGS="--verify-rows all"`, and says so;
- stops and restarts a server with a [persistent cache](server.md#persistent-cache),
  and requires the conversation's next turn to restore its prompt from disk
  (`test-http-real` with `HTTP_SMOKE_ARGS="--persistent-cache --max-cache-disk 8G"`),
  and once more with `--cached-states exact` for `EXACT_STATES_MODEL`,
  Qwen3.8-27B in MLX 4-bit by default;
- compares this build with `BASELINE`, which must have another build
  identity, in ABBA order (`test-performance-real`), every round at one
  [Neural Engine split](internals.md#neural-engine-prefill): a start of this
  build before the rounds calibrates it (or recalls this Mac's record), every
  round runs its share from its least chunk rows (a calibrated split of two
  shares, one in one step and one in two, at the larger in both), each must
  report the same share and rows, and the result names the split each round's
  start logged; output tokens and acceptance must be
  identical (`EXPECT_OUTPUT_CHANGE=1` allows changed outputs with acceptance
  within 0.02; the benchmark verifies up to eight rows a request
  (`--verify-rows all`), so outputs repeat and its times measure the
  backend, not the verify budget of [Drafts](models.md#drafts) nor a prompt that
  leads beside a streamed table's reads), and so must the bytes of the weight images
  both load (`dev/benchmarks/weights.py`); decode and prefill GPU time, with the cold
  prefills of short prompts (480 to 2016 tokens, one chunk each), and their wall
  times (decode milliseconds per output token, the cold 14K prefill's wall
  time and the short prefills' TTFT), which hold the host work between
  commands, may regress by at most the larger of 2% and
  twice the run's own ABBA spread, a spread above 5% fails as inconclusive,
  and this build's
  memory plan must hold, without the Neural Engine split, at least the
  context the baseline's holds without it. `ANE_FFN_SHARE=SHARE` runs
  every round at that share instead, which the split rounds to whole channel
  units (0.44 of the 27B's 34 runs as 15 of them, 0.441; 0: the GPU alone).

Where the Mac's memory cannot hold a model's weight images, or its largest
Metal buffer cannot hold one of them, as for Qwen3.8-Flash-Next,
`WEIGHT_DIGESTS_ARGS` streams its routed experts and PLE table in the loads
whose images are recorded and compared ([streamed experts](server.md#streamed-experts),
[PLE table streaming](server.md#ple-table-streaming)): it gives `weight-digests` the
`--expert-memory SIZE` and `--ple-memory SIZE` that `ORACLE_ARGS` gives the
runtime oracle, each SIZE a whole number of bytes or of `K`, `M` or `G`, such
as `7G`, in `verify-models` and in both builds of the comparison with
`BASELINE`. The layers' images then
leave out their routed experts, and a PLE table that streams has no image
(`ple.bin`): the engine reads those bytes from the source files, which
`verify --full` hashes, and the digests do not cover them. Any size a store
takes records the same images. Where the images and stores of a load exceed
the engine's Metal memory budget, `weight-digests` refuses it before loading
any image and names the options. An expert store is SIZE and stays so, all
of it its floor, in a tool (`dev/tools/LoadOptions.hpp`) as in `splash
serve`: an HTTP smoke streams the experts with `--expert-memory` alone in
`HTTP_SMOKE_ARGS`. Beside SIZE the store holds the memory of the model's vision
tower until the tower loads.

Results go to `build/release/<owner>--<repo>[--VARIANT]/`. The weight images
do not depend on the GPU, so each model's `weights.json`, recorded with the
same `WEIGHT_DIGESTS_ARGS`, must be identical on the two Macs. The unpinned
`verify-models`, run after the pinned ones while the default branch still
names the pinned commit, resolves the branch online, and its unreachable-Hub
restart must fall back with the Hub's reason. The agent
clients depend on neither the model's format nor the GPU: run the smoke
scenario once per Mac, with the five clients split between the Macs, and
`AGENT_SCENARIO=complete` for one model when the client integration changed.
Expect about 1.5 hours on an M5 Pro and 2.5 hours on an M3 Max, most of it in
the three 27B comparisons. A laptop can cap its GPU power during a long
comparison and so make it inconclusive; rerun `make test-performance-real` for
that model alone once the Mac has cooled.

`.venv/bin/python dev/tools/kernel_identity.py BASELINE/build build` compares
the AIR of each kernel the decode path may run in the two builds'
`splash.metallib` (`--match` for others) and lists those that differ. It is a
diagnostic, not a check a release must pass: a kernel whose code differs says
where to look and what to measure, since its code can change, as when it
comes to share a body with another kernel, while its outputs and speed stay
as they were; a release is judged by its outputs, within the tests'
tolerances, and by its speed. The helpers a kernel's module defines are
compared in the order they appear there, not by name: C++ names them for
their template values, which a kernel template that gains a value renames
without changing their code. So are its classes' names in the alias metadata,
which the same change renames, and the names of its structs, classes and
unions: C++ numbers the lambdas' anonymous classes across the source file,
and the library's linker gives each type layout the name of the first
module's type of that layout, so a struct of an existing layout added
anywhere renames it in every kernel, and numbers the types of one name across
the library (`%union.anon.N`, `%"class.metal::cooperative_tensor.N"`), so a
change anywhere renumbers them in kernels it did not touch.

Two pairs of constants in `runtime/engine/Protocol.hpp` and `server/protocol.py`
version what the server and the engine exchange. When the native wire layout
changed since the last release, bump `kProtocolVersion` and `PROTOCOL_VERSION`
together; each side refuses frames of another version. When a field of the
status document the engine writes was removed or changed meaning, bump
`kStatusSchemaVersion` and `STATUS_SCHEMA_VERSION` together; the server refuses
a status document of another schema. An added field keeps the version, as
`weights` did in 1.2.1 and `ane_ffn` in 1.3.0. Builds between releases share a
version while its layout changes.

## Local benchmarks

From a source checkout with the model installed, use the native benchmark for
prefill, decode and batch measurements:

```sh
make test-performance-real MODEL=mlx-community/Qwen3.8-27B-4bit
make test-performance-real MODEL=mlx-community/Qwen3.8-27B-4bit BASELINE=/path/to/baseline
```

The first characterizes this build: the decode widths B1-B4, a 14,096-token
partial-prefix request and the cold prefills of short prompts, three samples
each, in
`build/release/<owner>--<repo>[--VARIANT]/backend-benchmark.json`;
`make benchmark-backend MODEL=...` adds the 2K to 128K contexts the memory
plan holds; `backend-benchmark --context-lengths` sets those contexts, and
`--short-idle SECONDS` leaves the engine idle before each short prompt, so that
its first tokens are those of a next turn after that pause. The second
compares this build with a retained checkout's in ABBA
order, as the release check does ([Release check](#release-check)), and writes
`backend-regression.json` there. Each round must report every requested sample
exactly once per decode width, partial request, short prompt size and
transcript, even with `EXPECT_OUTPUT_CHANGE=1`. Neither command compares
engines or tests agent task quality.

A change of arithmetic that moves outputs (`EXPECT_OUTPUT_CHANGE=1`) is
measured by its next-token distributions instead. The benchmark's `logits`
scenario dumps the full-vocabulary logits after 16 prefixes of each of the six
transcript requests' 256-token greedy answers, the score-only requests cold and
`--logits-width` at once so that they prefill beside each other, and
`dev/benchmarks/logit_compare.py` compares a dump with one whose prefixes it
scored (`--logits-from`): top-1 agreement, mean and p99 KL and the next-token
NLL change, failing past `--min-top1`, `--max-mean-kl` and `--max-p99-kl`. A
dump is three files, `sequences.txt`, `records.txt` and `logits.f32` (fp32
rows, little-endian as numpy's tofile writes them), so that another
engine's logits after the same prefixes compare the same way:

```sh
build/engine-tests/backend-benchmark build/splash.metallib "$MODEL_ROOT" --scenario logits --logits /tmp/base
build/engine-tests/backend-benchmark build/splash.metallib "$MODEL_ROOT" --scenario logits --logits /tmp/b4 --logits-from /tmp/base --logits-width 4
.venv/bin/python -m dev.benchmarks.logit_compare /tmp/base /tmp/b4
```

The second line also measures this build's noise floor: the same prefixes
prefilled four at a time. The benchmark starts four lanes, as `splash serve`
does by default; `--lanes N` starts N, as `--max-concurrent-requests` does,
for a `--logits-width` of up to N.

A change of the weight images' layout (`EXPECT_IMAGE_CHANGE=1`) makes
`backend_regression` report the images it changed instead of failing on them.
Both builds must still report at least one image, each with a distinct
component name, a positive byte count and a valid SHA-256 digest.

`decode-profile --dispatch-list FILE` writes the profiled B1 cycles'
dispatches in order with their GPU time. Its `--verify-rows all` verifies
up to eight rows a request, as `backend-benchmark` does, so two
builds' runs take the same steps and route the same experts, and its
`--step-rows T` has every step take T rows, for a step's cost by its rows; each width also reports its tokens per
cycle and wall ms per token, and prints its fused cycles in the order they
ran and their mean: a greedy prompt runs the same cycles every time, so two
builds compare cycle by cycle.

To compare the model's numerics with another engine on the same weights,
`make teacher-logits MODEL=... TEACHER_LOGITS_ARGS='TOKENS OUTPUT --window END:ROWS ...'`
writes the installed model's teacher-forced next-token logits for the
little-endian uint32 token IDs in TOKENS (`dev/benchmarks/teacher_logits.mm`).
END is the zero-based index of the last token to predict, and ROWS a positive
multiple of 8 below END: the window holds the fp32 logits of the prefill's
final position and of ROWS decode positions after it, each computed by a verify
row forced to the true next token, in `OUTPUT-END.f32`. `--window 32:8` needs
at least 33 IDs: it prefills the first 24 and writes nine full-vocabulary rows,
predicting the tokens at indices 24 through 32. It prints how well the rows
predict the true tokens. To compare windows with the same END, run them
separately with different OUTPUT prefixes.

The tool also takes `--kv-format`, `--state-format`, `--activations`, `--weights`,
`--expert-memory` and `--ple-memory`, and, with `--captures yes`, writes the
rows of the target layers the model's draft reads (its `target_layer_ids`: each
layer's output rows, or, for Inkling 2, the rows passed into each application
and at id 48 the final norm's, [Drafts](models.md#drafts)) at the positions a
window's prefill computed, in one chunk, to `OUTPUT-END.captures.f32` (fp32,
a row per position of each layer's hidden values in the draft's layer order),
which a reference's residuals after those layers compare with, or Inkling 2's
after the application before each id
(`dev/tools/flint_reference.py` writes Flint's,
`dev/tools/inkling2_reference.py` Inkling 2's and
`dev/tools/muse_glimmer_reference.py` Muse Glimmer's, `residuals.npy`): a draft of
the layers to compare, such as a test draft whose `fc` reads them, makes them
its captures. With `--draft yes` it writes the draft's lattice of each
window's first decode cycle to `OUTPUT-END.draft.json`: the cycle's anchor
(the first forced id) and its position, each proposal position's sixteen
candidates (seven positions, or fifteen where a lone lane drafts sixteen rows,
[Drafts](models.md#drafts)) and their unary scores (the draft's logits of
them, finished as the target's head but for its softcap), the edges to them
from each candidate of the position before (from the anchor for the first)
(`RuntimeInstrumentation::lastDraftLattice`), which a reference forward of the
draft fed the same captured rows and ids compares with. `--captured-rows FILE`
has the draft
read FILE's rows in place of those the target captured at those positions
(`RuntimeInstrumentation::replaceCapturedRows`), so that the draft and a
reference's read the same rows: whole rows laid out as `--captures yes`
writes them, each value a bf16, that cover the prefill; an empty file is
refused. `--captures yes` beside it writes the rows the draft read, FILE's;
to save the target's own, leave `--captured-rows` out.

`python dev/tools/muse_glimmer_reference.py MODEL TOKENS OUT_DIR` runs Muse
Glimmer's forward as the checkpoint's reference implementation defines it, in
numpy fp32, one layer and one projection at a time, from a GGUF whose tensors
it dequantizes or from a checkpoint's directory: its release's, its Model
Optimizer one's, its packed INT4 one's or an MLX conversion's, read without
the GGUF's conversion. From a GGUF it rotates the adjacent RoPE pairs its
`attn_q` and `attn_k` rows hold, where the engine's plan restores them
half-split, so the two read the file independently. `logits.npy` holds the
logits after each prefix of the tokens, row i after the first i + 1, which is
the `teacher-logits` window row that predicts token i + 1 of the same IDs;
`residuals.npy` the residual stream's rows after each attention and each FFN
of the layers `--residual-layers` names, of which a layer's rows after its
FFN are those `--captures yes` writes at the draft's ids 1, 13, 25, 37 and
49; and `logits.f32`, with `sequences.txt` and `records.txt`, the logits
after `--records` prefixes, which `dev/benchmarks/logit_compare.py` compares
with the engine's (`backend-benchmark --logits-from` scores the same
prefixes). With `--draft DIR --draft-anchors POSITIONS` it runs the model's
DFlash2 draft too, from its release's `config.json` and BF16 or packed INT4
weights, after the target, and writes `draft.json`: at each anchor
the candidates, unary scores, edges and greedy chain, in the layout
`teacher-logits --draft yes` writes the engine's lattice in. The draft reads
the reference target's own rows, so the two references chain with no engine
between them, or, with `--draft-context FILE`, the rows `--captures yes`
wrote, so that the engine's draft and the reference's read the same rows;
`--draft-rows` sets the block's rows (8; on M5 and later Macs a Muse Glimmer
cycle of one lane drafts 16).

`python -m dev.tools.draft_golden METALLIB MODEL_ROOT GOLDEN_DIR WORK_DIR`
grades the installed model's draft against a reference's golden vectors,
opt-in like `test-real` as it needs the model and the vectors: for each
golden block, `teacher-logits` runs the block's anchor after the golden
captured rows (`--captured-rows`, bf16 activations and KV), and the draft's
candidates, unary scores, softcapped selector scores and greedy proposals
are held to the golden set's tolerances, by default its `af4g64` outputs,
the draft as Splash quantizes its projections (the README of the
Inkling-2-Mini oracle's golden vectors states the layout and the rules). On
an M5 Pro, the Inkling-2-Mini draft's preview revision (499fbb70) passes all
33 blocks of the oracle's five prompts: unary scores within 0.84 of the
reference's (tolerance 1.5), softcapped scores within 0.43 (1.0), and its 168
graded proposals equal.

`benchmark-backend` lists the contexts the memory plan cannot hold in its
report. Its cache checks reuse each context's cached prefix, so they need that
memory free: when other programs leave too little, the engine evicts cached
prefixes and the checks fail, naming what each lookup found.

## Comparing greedy Chat replies

Save each probe as a JSON request for Chat Completions. With one local
server running alone, send the probes in order, without appending turns:

```sh
python3 dev/benchmarks/greedy.py --repeat 3 request.json > build/greedy.json
```

Supply several files for an ordered sequence. The client uses port 8000
(`--port` to change it) and `SPLASH_API_KEY`. It sets temperature zero and
turns off streaming. Each request gets a private cache salt for the first
three rounds, then all requests share one new salt for three more. Check
`usage.prompt_tokens_details` for actual reuse. Each case compares against
its first private reply, ignoring generated call IDs. The first difference
is a zero-based character in the decoded field. Chat exposes neither raw
output token IDs nor the target's top logits. Keep reports private because
they include tool arguments and differing characters.

Repeat with the same request files, build, target and draft revisions,
changing only `--verify-rows auto` to `all`, then only the KV format.
Compare the request digest, server identity, speculation counts and reply
digests across runs. A stable wrong answer alone says nothing about cache
reuse. A difference isolated to shared salts warrants checking cached
boundaries, while variation with private salts merits checking verification
shapes and [sampling](api.md) before attributing it to the model.

## Speed against other engines

`dev/benchmarks/speed.py` times any server that streams an OpenAI-compatible
`/v1/chat/completions`, from the client's side, so Splash and other engines
serving the same model file on one Mac are measured the same way. It needs
Python 3.9 or later and no packages; to run it without a checkout, copy it
with `dev/benchmarks/speed_prompts.json`. With a server running:

```sh
python3 dev/benchmarks/speed.py --engine splash http://127.0.0.1:8000/v1 --out splash.json
```

It takes the first model `/v1/models` lists (give another after the URL),
sends two short warm-up requests, then measures two cases:

- `short`: the 16 coding prompts the Splash 1.0 launch measured decode with
  (HumanEvalPack prompts, the first 16 single-turn ones of SPEED-Bench's
  qualitative coding category that it publishes whole), one at a time, each
  to at most 1,024 tokens; `--concurrency 1,4`
  also sends them four at a time;
- `long`: a prompt of about 32K tokens (`--long-tokens`) built from the same
  prompts, three times, each behind a new random tag so that no cache holds
  it, and each followed by the same request again (`long replay`), which a
  prefix cache answers.

Requests are greedy with thinking off
(`chat_template_kwargs.enable_thinking`) unless `--temperature`, `--top-p` or
`--thinking on|server` say otherwise; `--extra-body` adds fields to every
request. The table gives each case's median TTFT; prefill tok/s, the cold
long prompt's tokens the server did not report cached over TTFT; decode
tok/s, the completion tokens after the first over the time from the first
streamed token to the last, as the mean and standard error over requests;
and, for concurrent runs, aggregate tok/s, all their completion tokens over
the run's wall time. Token counts are the server's usage
(`stream_options.include_usage`); a server that sends none is counted by its
streamed chunks, marked `~`. The `--out` JSON holds every request. A decode
rate follows the text each answer takes, so read a difference smaller than
about two standard errors as noise. Each concurrency and pass sends the
short prompts behind a tag of its own, so that none reads what an earlier one
left in the server's prefix cache; a second run against the same server finds
them there, which `--nonce SEED` avoids by starting each tag with SEED, the
same text for every engine given the same SEED.

To compare engines, run them on one Mac, plugged in and otherwise idle, one
engine loaded at a time, on the same model file with the same options: serve
one, run the script, stop the server, serve the next. Then print the runs as
one table, which notes runs whose Mac, settings or prompts differ:

```sh
python3 dev/benchmarks/speed.py --report splash.json llama.json
```

Give each engine a label and its own base URL, and after them its model's
name where its `/v1/models` lists more than one (the script takes the
first), such as `--engine llama.cpp http://127.0.0.1:8080/v1` for
`llama-server -m MODEL.gguf --jinja --port 8080`. LM Studio serves on port
1234 and Ollama on 11434 by default, oMLX on 8000 like Splash. An engine
serves at most its parallel slots at once and queues the rest (llama-server's
`-np`). The script names an engine that streamed reasoning with thinking off:
it takes another switch, such as Ollama's
`--extra-body '{"reasoning_effort": "none"}'`.

## Serving benchmark

`dev/benchmarks/serving` measures a server under concurrent requests and
compares builds of different trees, such as a release candidate with the last
release, on one Mac. Each run starts the tree's own server, so every tree is
measured through the same OpenAI API whatever its native wire and status
schema, and the client times what a user sees.

| Scenario | Requests |
| --- | --- |
| `churn` | three clients, each sending 1500-token answers to prompts that grow every round (about 16K tokens, then more; `CHURN_BASE`/`CHURN_STEP` words), every fourth round resending its conversation, the first requests in a fixed arrival order (`--order 2,0,1` or `0,1,2`, 0.6 s apart), for `--minutes`; `/status` every 2 s |
| `ttft` | for each N of `--n`, on a fresh server: N conversations cache an ~8K-token prefix one at a time, then send it with distinct ~300-token suffixes at the same instant, `--rounds` times, each round recording its `/status` counters' changes and the largest `memory_governor.claims` its samples showed; `/status` every 0.5 s |
| `serve1` | one request at a time on an idle server, cold prompts of about `--sizes` tokens (300, 2K and 14K): time to first token and decode milliseconds per token; the `/status` each request waited idle for, and one after the last |
| `warm` | per cached depth of `--sizes`, a fresh cold prefix, then 2 discarded and 8 measured ~300-token suffixes after it: the server's prompt time of each (`--trial` picks the texts, the same for every tree); `/status` as `serve1` |
| `agent` | `--conversations` (4) coding-agent tool loops of `--turns` (12) turns that only grow: every turn all of them send, at the same instant, their conversation with the model's own last reply as an OpenAI client sends it back (its reasoning, its text and its tool call) and the tool's result after it, about `--turn-tokens` (1,000) tokens of source; they share their system prompt, with a guide of as many tokens, and their tool. The next turn starts `--gap` (0.5) seconds after the last reply, a tool that returns at once; `/status` at each turn's start and after the last turn's writes |
| `edit` | `--conversations` (2) chats, one request at a time, each a turn, the chats taking turns, `--gap` (8) seconds after each reply, a user's pace: built over `--turns` (8) turns of a user message of about `--turn-tokens` tokens and the model's reply (`build`); then, at the turns a quarter, half and three quarters in, the conversation up to that turn's message sent again (`regenerate`), sent with another message in its place (`edit`), the edited branch taken a turn further (`follow`) and the original conversation, whole, a turn further (`return`); `/status` as `agent` |
| `drift` | one chat of `--turns` (300) turns, one request at a time, each a user message of about `--turn-tokens` (128) tokens of source and a greedy reply of at most 32 tokens, `--gap` (0.5) seconds after the last reply: each turn restores the state the turn before cached and caches the next; from the second turn, every 10th is sent again under a `cache_salt` of its own (`fresh`), a prefill of the whole history the cache does not serve, and the two replies compared chunk by chunk; 300 turns hold about 55K tokens and 30 comparisons; `/status` as `agent` |
| `load` | for each N of `--n`, on a fresh server: N clients for `--minutes`, of every five two running agent sessions (`agent`'s conversations, one at a time, of `--turns` (32) turns, each adding the model's reply and a tool result of about `--turn-tokens` tokens), two short chats (four user messages of about 256 tokens of source, replies of at most 128) and one long cold prompts (a document of about 16K tokens no request sent before, answers of at most 256); their first requests spread evenly over 10 s, each next one after an exponential wait of `--gap` (0.5) seconds on average, or a refusal's Retry-After where that is longer; 5 % of the requests given up after 0 to 63 output chunks; `/status` every 5 s. `--mix decode` makes every client ask, after the agents' guide, which the cache holds after the first request, for an explanation of the guide line by line, longer than its reply's `max_tokens`, so that decode takes the GPU's time: a reply that runs to its `max_tokens` is as long on every build, and one that ends on its own ends where the build's greedy choices take it; the `max_tokens` go from 1,024 to 2,047 in steps of 389, wrapping, by the session's number in its level, so that every level asks for the same lengths in the same order, spread over the range from its first dozen; `--no-max-tokens` sends no request's `max_tokens`, as most clients do, so that each start reserves the KV of the engine's projected output, 4,096 tokens, and a decode reply ends only where the model ends it or the context does |

Every request timestamps each chunk of its stream that carries output of any
kind; its gaps are the waits between its token events (G4, below). Each request
may take `--request-seconds` from its send (by default twice the longest request
measured on any Mac). A request the client gets no whole answer to is
unanswered, the server's failure: one the server keeps streaming past that
time, though its keepalives hold the connection open, or one whose connection
fails or closes before the stream's `data: [DONE]`. It ends `serve1`, `warm`,
`agent`, `edit` and `drift`, ends `ttft` as one of its warm-ups and fails its
round otherwise; in `churn` its client records it, with its chunk times and
why, and stops.

### Mixed traffic: `load`

`load` measures what users of a server see under concurrent mixed traffic.
A session goes on from a whole answer; a request its client gave up on, or
that the server refused past its capacity (a 503 `frontend_overloaded`,
which asks the client to come back), is sent again; one the server failed or
left unanswered ends its session, and its client starts the next; a cold
prompt is never sent twice. Each N numbers its sessions apart from the
others', so that no level sends an earlier one's conversations or cold
prompts again, which a `--persistent-cache` the levels' servers share would
still hold.

Requests past the server's lanes wait in its queue, and past its `--queue-size`
it refuses them: give the server a `--queue-size` of at least the largest N,
such as `--server-args '--queue-size 64'` (`auto`, the default, is twice the
server's `--max-concurrent-requests`, at least 32, and a size below
`--max-concurrent-requests` is raised to it, with a warning), so that a run
measures queueing and not refusals, as a refused request's time to first token
counts from its last send.

Measure text without the model's vision tower, whose weights a text load never
reads (on a 24 GB Mac serving Qwen3.6-35B-A3B, 860 MiB, about a third of what
its memory plan leaves for states and KV): `run.py` installs the model
`--language-only` unless given `--no-language-only`, and a `--model-root` must
be an installation prepared with it, whose link `install/models.py --model MODEL
--language-only link` prints.

Each request records when it was sent, how long the server queued it
(`queue_to_start_ms`), its first output of any kind and every output chunk's
arrival, and ends as `done`, `cut` (given up), `refused`, `http_error` or
`unanswered`. Once the load window is over the clients finish the requests they
have in flight and the run waits for the server to go idle.

The summary, which `run.py` notes in `LABEL.out` for each concurrency and
`check.py run` reads out, gives over the load window:

- the requests by outcome and those not answered by kind and code;
- time to first token, queueing, time per output token after the first (TPOT) of
  each whole answer, from its first chunk to its last over its tokens less one,
  by its usage, as a tool call's arguments come in fewer chunks than tokens,
  else a chunk a token, inter-token latency and decode gaps at p50, p95 and p99
  by nearest rank and their largest, of all requests and of each role's, where
  chunks less than half the shortest decode command apart are one token event's
  and each token of an event waited the gap before it over the event's tokens,
  as `/status` `metrics.itl_ms` divides a gap, leaving out the last event of a
  request not answered whole, which its end may have cut short, and the decode
  gaps are those G4 judges, an unanswered request's open gap, up to when its
  client stopped waiting, among them;
- the tokens after a request's first that no interval timed and the requests of
  more than one token none did (`untimed`);
- the tokens prefilled, the answers' prompt tokens less those cached as their
  usage counts them, and each role's share of them;
- output tokens a second;
- the least, mean and largest of memory pressure, Metal memory, what the memory
  governor charges, the engine's footprint, active KV, KV allocated, cached KV
  pages, cached states, their count, their share of the bytes cached states and
  cached KV pages hold and the cached KV tokens a cached state, the state
  buffers allocated and the state pool's idle buffers of each kind, the SSD
  cache's use, the lanes in use, prefilling and decoding, the queue, whether a
  request waited in the queue while a lane was free (its mean the share of the
  samples that saw one), the requests held behind a refusal and those waiting
  for memory, and the Metal memory no account of the memory governor charges and
  the footprint outside Metal memory, the host's own;
- the load window in twelve equal windows, each with those at their least, mean
  and largest, the rise of cancellations, prompt and reused tokens, prefill and
  decode wall time, SSD writes and reads and spilled KV, and its requests'
  outcomes, latencies and output tokens a second;
- and the recovery: how long the server took to go idle; and, read 12 s later,
  past the state pool's trim (an engine that has held no request for 10 s gives
  back the pool's buffers beyond the next lane's), the rise of its request
  counters, the `/status` values of the idle before the load and after it, and
  what the idle after held beyond the idle before:
  - Metal memory and footprint less what the KV pool's allocation, which keeps
    the extents it emptied until a reclaim, and the state buffers, cached or
    idle in the state pool, took on (`retained`), the memory the load left that
    nothing holds;
  - the state pool's idle buffers, which it keeps for the lanes to come until
    that trim or a reclaim, their bytes (the state buffers less the cached
    states) and their count by kind (`idle_pool`);
  - and the Metal memory no account of the memory governor charges, which grows
    only by what the Metal backend allocates untracked, as the governor charges
    every buffer the backend tracks, and only until that passes the reserve the
    governor charges for untracked memory, and the footprint outside Metal
    memory, which a leak of the host's grows (`leaks`).

Then, once the SSD cache has written nothing for 15 s, as the load's last
restore points come due for their copies 10 s after their publication, about
when the pool is trimmed, the level's clients, at most the server's lanes, each
send a cold prompt of about 256 tokens, answered with at most 8 tokens, at once,
the first burst after the trim, whose starts allocate their lanes' state buffers
again, and then again at once while the pool holds the buffers the first
allocated (`bursts`: `trimmed`, `warm`): each burst's start waits
(`queue_to_start_ms`) and first tokens at p50 and their largest, and from the
idle before it to the idle after it the rise of the state pool's idle buffers
(`pool`), what its lanes allocated anew, and of the SSD cache's writes
(`written`). What the first's starts wait beyond the second's is what the trim
costs the next burst: a start waits for its lanes' claims, the reclaims they
make included.

Without `--persistent-cache` the cache copies restore points ahead beside its
lanes' commands for a minute after a claim reached it, as at the memory wall:
where the load's claims did in its last minute, the load's last restore points
are copied beside the first burst, past the quiet, and where a burst's claims
reach the cache its reclaims write and the copies go on beside the next; a
burst's own restore points are too shallow to be copied ahead. Those writes slow
first tokens, so the bursts' first tokens are compared only where neither wrote.

With `--release`, the run then asks the idle server to release its memory (`POST
/v1/memory/release`), waits until its cached states are gone, written to the SSD
cache or dropped, and reports the `/status` values then and how long that took
(`released`, `release_s`): what memory a release gives back. That writes the
cached states and KV to the SSD cache, which lengthens each level.

A soak is a long load run at one concurrency with `--soak`, under server options
that admit every client and keep it short of memory, such as `--n 64 --minutes
240 --soak --server-args '--queue-size 64 --max-memory SIZE'`. Its check reads
out each of its twelve windows on a line and judges its drift (Soak): what its
last third of the load window measured against its second, the first taken by
the ramp and the caches filling. Its gaps are noted against the same target as
any load's: decoding lanes held up by memory pressure or a claim waiting for
memory count against it as those a prefill unit holds up do. A decode command
reading from the SSD lengthens the decode cycle of the span between the two
samples it ran between, so that once more than one span in a hundred holds one,
its read widens the target and does not count against it. Each gap past G is
noted by the cause its server counted.

### Rounded states: `drift`

`drift` measures whether rounding a conversation's cached state, which a
default server keeps as int8 codes and each turn restores and caches again,
builds up over hundreds of turns. Each comparison records the leading
content chunks, a token each, that the turn's reply and the fresh prefill's
share, and the prompt tokens each found cached; `check.py run` lists them by
turn and gives their share of the longer reply on average over the first
third of the comparisons and over the last, and a comparison whose fresh
prefill the cache served is invalid. A greedy reply also changes with how
its prompt was chunked, so even an exact restore does not agree with a
fresh prefill on every token: run it once more with `--server-args
'--cached-states exact'`, whose restores are the states cached bit for bit,
and compare the two runs' last thirds. Run both with `--verify-rows all`
among the server's arguments, under which a greedy request repeats its
output alone on the server ([Sampling](api.md#sampling)).

### SSD writes: `agent` and `edit`

`agent` and `edit` measure what the SSD cache writes for the prefixes requests
reuse; run them with the cache options to measure, such as
`--server-args '--persistent-cache --cache-dir DIR'`, and a `--max-memory`
under which the cache gives states up, or its reclaims write nothing. A
persistent cache copies a restore point every 2,048 tokens of a
conversation whatever the gap between turns; a temporary cache copies one 10 s
after its publication unless its conversation went on from it first, so there
`--gap` decides which writes a run measures. Each
request records its time to first token, to its first output of any kind (a
turn may answer with reasoning and a tool call alone), and the server's count
of its prompt: its tokens, those the cache held (`cached`), those whose KV it
read from cached blocks past them (`deduplicated`) and those it computed. Each
turn records how far the cache's `/status` counters rose from its send to the
next turn's: `disk.written_bytes` and `read_bytes`, the states written
(`state.offloads`), given up and read back, the restore points copied, gone on
from and refused (`disk.write_behind`), the KV pages demoted, copied ahead and
restored, the lookups past a lost state, and the tokens reused. After the last
turn the run reads `/status` until the cache has written nothing for 15 s (at
most 120 s): the conversations' last restore points are copied 10 s after
their publication, and that tail is reported apart. The summary, which
`run.py` notes in `LABEL.out` and `check.py run` prints as readouts, gives the
bytes written during the turns, per request (one turn of one conversation) and
per 1,000 prompt tokens, by cause as `disk.written_by` counts them, whose sum
is close to the bytes written, not equal: states, KV pages demoted by reclaims
or copied ahead for restore points, and those `spill` requests wrote through;
the share of the prompts' tokens the cache held, a `drift`
run's fresh prefills, which the cache cannot serve, left out; and each kind
of turn's median and longest time to first token (`first` and `loop` in
`agent`). The tool results and user messages are slices of the client
interpreter's standard library sources, the same for every tree, whose digest
the summary records; the model's replies, which the conversations send back,
differ from run to run.

```sh
.venv/bin/python -m dev.benchmarks.serving.run --tree TREE --machine m6 \
  --model ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0 --revision <commit> \
  --draft-model DRAFT --scenario churn --order 2,0,1 --minutes 15 --label LABEL --out RESULTS
```

### A run and its files

`run.py` installs the model with the tree's own installer, offline, or takes
`--model-root`; refuses a port that already answers; checks that `/status`
names the server it started (`instance.pid`) and the build of the tree's
sources (`identity.cache.build_id` against the tree's own
`dev/tools/build_identity.py check` with its Makefile's constants); runs the
scenario; and stops the server with SIGINT, or, when it outlasts that, SIGTERM
after 60 s and SIGKILL after 30 s more. Beside the client's
`LABEL.events.jsonl` and `LABEL.status.jsonl` it writes `LABEL.out`, whose last
line is `DONE` only once everything completed, `LABEL.meta.json` (binary
SHA-256, build id, model, spawn-to-ready seconds and whether the binary had
started on that Mac before, host memory and pressure, process snapshots at
the start, middle and end of the scenario while the server serves, the pids
the run started, each server's stop, the signals it took and its exit code,
and for a run that did not complete why and whose failure that was: the
server's, which exited, was not ready in time, failed a request or, once
ready, did not let the scenario end, a client's, which raised an exception
of its own, or `run.py`'s refusal to measure) and on the M5 Pro
`LABEL.idle.jsonl`, its idle time and sleep assertions every 10 s. It
refuses any output directory that resolves, through whatever symlinks, into
`~/.cache/huggingface` or an `install/models` directory, and
`--persistent-cache` among the server's arguments without a `--cache-dir`,
each whole or by a prefix, which the server's parser takes for it: in the
user's default root a run's cache shares the root's size limit with every
other Splash cache of the user's, the app's among them, and evicts their
idle namespaces, so a run, on a shared Mac above all, keeps its persistent
cache in a directory of its own.

### Judging runs

`check.py` judges runs:

- `run RESULTS LABEL [--minutes N] [--streamed] [--build BUILD_ID]` checks one
  run on its own and exits 1 on any failure; `test-pressure-real` runs it on
  its churn run.
- `compare A1 B1 B2 A2`, each run as `RESULTS/LABEL`, compares two builds on
  four runs in ABBA order on one Mac: each run must pass its own check on a
  quiet machine, the two A runs and the two B runs must each be one build,
  and every measured metric (churn's TTFT, completion latency and
  decode milliseconds per token, ttft's TTFT per concurrency, serve1's TTFT
  and decode per size, warm's prompt time per depth, agent's and edit's TTFT
  per kind of turn) must pass the release check's speed rule
  (`dev/benchmarks/abba.py`).
- `scorecard BASELINE RUN [RUN ...]`, each a `load` run as `RESULTS/LABEL`,
  puts each level the baseline shares with a run in a markdown table, a row a
  measure and a column a run: output tokens a second, then of all requests
  and of each role's the whole answers, the time to first token, TPOT,
  inter-token latency and decode gaps at p50, p95 and p99, and the decode
  gaps' largest, each run's value with its change against the baseline's.
  Nothing in it passes or fails: a server trades latency against
  throughput, and the trade is weighed whole. Each level is summarized again
  from its requests' records, so a baseline recorded by an earlier harness
  is measured as the runs are. A run whose clients sent other work than the
  baseline's at a level they share (machine, model, load window, roles, agent
  turns and tool results, gap, `max_tokens`, the client's Python, whose
  standard library is the prompts' text, or the decode mix's ask and its
  `max_tokens`, which a start before the current ones does not record, so that
  decode levels recorded before them are refused) refuses the whole card: it
  prints an INVALID line naming what differs, no table, and exits 1. A machine
  that was not quiet is noted. Each run's own check judges its correctness
  and stability.

Use four distinct run labels or directories with the same machine, model
revision, draft, server arguments and client settings. Each run may use
its own empty `--cache-dir`. Keep the same `--trial` for warm runs and
the same `--order` for churn. The comparison checks the recorded workload,
including the prompt or source digest where available. Fixed workloads
must cover the same cases and sample counts in each run. Churn runs for a
fixed time, so a faster server may complete more requests. A metric missing
from one round invalidates the comparison.

For `churn` and `serve1`, each completed request must report a nonnegative
integer `completion_tokens` count or the run is invalid. Only counts of zero
or one allow the comparison to omit that request's decode time.

A run measured nothing and is to be repeated when it did not end with `DONE`
for a reason other than the server's; served a build other than `--build`;
with `--streamed`, did not start with its routed experts streamed; as a
`churn` or `serve1` run, lacks an output token count as above; as an
`agent`, `edit` or `drift` run, made no request or has an answer that lacks
its prompt length or a cached token count of at most that length; or, as a
`drift` run, made no comparison or one whose fresh prefill found tokens
cached. Only a
timed comparison needs a quiet machine: `compare` also fails a run that saw a
`serious` or `critical` thermal sample, found the GPU still busy after its wait
for idle (`--gpu-idle-percent`), on the M5 Pro was touched within a 10 s
sampling period or saw a sleep assertion held by a process it did not start
other than `powerd`, or had a process it did not start among the top five by
CPU at 24 % or more. `run`, whose gates judge freezes and correctness, which
these do not excuse, notes them.

| Gate | Rule |
| --- | --- |
| G4 | the stall guard on the client gaps between token events (chunks less than half the shortest decode command apart are one event's; a request its client gave up on counts those before, an unanswered one its open gap, up to when the client stopped waiting): the largest at most 10 s, and a `churn` run's p99 at most 5 s; every gap past 2.5 s is listed. A `load` run's gaps are a latency its server trades against throughput and first tokens, which `scorecard` weighs beside a baseline's, not a gate: at each concurrency the check notes their p99 against a target, 1.15 G, G the decode gap the server sizes contended prefill work by (`scheduler.decode_gap_target_ms`, 500 ms where the server reports none), and the decode cycle at the width its lanes decoded at, the p99 of the mean cycle (`metrics.decode_cycle_ms` over `scheduler.decode_batches`) between each two `/status` samples a decode command ran between, as a lane waits at most for a contended prefill unit and the decode command after it; and the contended units' p99 (`scheduler.contended_prefill_ms`) against 1.15 G: a unit takes the rows the server's cost line puts within G, a rest within a tenth past G runs whole, and the line erred by 5 % at p99 on the 48 GB M5 Pro; a contended unit but its prompt's last two holds at least 512 rows, or where the Neural Engine split is on (`ane_ffn.minimum_rows`) its least rows where more, a rest within a tenth past those runs whole, and with the split the units before it share a rest below its least rows, so the p99 of the units the server sized by that floor and of its rests (`scheduler.prefill_unit_causes` `floor` and `rest`) takes the place of 1.15 G in both targets where it is longer (on the 48 GB M5 Pro, whose split takes 517 rows where G holds about 300, such units took 0.77 to 1.9 s on 1.8.2) |
| G8 | no engine restart, failed request (an HTTP error but `context_length_exceeded` or a `load` request's refusal past the server's capacity, an error event in a stream the server had begun, a request of a failed TTFT round, or one `/status` counts in `requests.failed`), unanswered request, Metal failure or loop tick of 5 s or more, no exit, late start or failed request that ended the run, and every server stopped by SIGINT alone with exit 0, the engine it started gone within SIGINT's grace too |
| G9 | the memory accounts sum to `charged_bytes` in every sample, no request waits 30 s for memory while nothing ahead of it makes progress (`admission.stalled_wait_ms`: how far into the engine's resource wait limit, which restarts while a lane ahead of the request works, the request furthest into it is), nothing is owed in each server's last sample (a `load` level's idle after its bursts, or after its release with `--release`), and at each `load` level the Metal memory held by nothing (`retained`: Metal memory less what the KV pool's allocation and the state buffers took on, as the engine allocates the rest at its start) did not rise from the idle before its load to the idle after it, as on 1.8.2 at every level on the three Macs; the longest wait for memory, whatever refused it and behind progress or not (`memory_governor.claims.oldest_ms`), is reported: a request that has waited is served in arrival order behind the work sent before it ([memory claims](internals.md#memory-claims)), as long as that work runs |
| Conversation | Every answer must report the prompt length and the cached token count, or the run is invalid. Each growing turn after the first (`agent`, `drift` or the build phase of `edit`) must reuse at least 90% of the whole KV pages (`kv.block_tokens`) of the prompt it shares with the previous turn: the leading tokens both prompts render to, which the client reads from `/apply-template` and `/tokenize` before the turn, since a chat template may drop an earlier reply's reasoning once a new user message follows. A reply whose text spells one of the tokenizer's tags, as that of a model that opens a second think block does, is text once the client sends it back: the server counts every prompt that holds it as more tokens than `/tokenize` reads. A reply the model generated as other tokens than its text encodes to, more or fewer, the server reads as those ([output limits and streaming](api.md#output-limits-and-streaming)). Where the counts of a prompt or of the previous one so differ, the prompt is judged if it holds every token the client read of the previous one: it then shares all of that one, as the server counted it. A run is invalid where the counts differ otherwise: in a conversation's first prompt, which holds no reply, or in one of two consecutive prompts of which the later does not hold all of the earlier. Its first tokens must arrive within 10 s or three times the prefill time for the tokens past the shared ones at the run's median pace, whichever is longer. |
| Store | a regrown expert unit taken back within 60 s of its regrow is counted; a second such take back within 60 s of the one before is an oscillation and fails |
| Churn | the run lasted its load window (`--minutes`) and every client completed a request |
| Soak | a `load --soak` level's load window in thirds, its requests and samples summarized again: of its last, the first tokens at p50 and p99, the decode gaps at p99 and the footprint outside Metal memory on average, which a leak grows, at most 10 % more than of its second, and its output tokens a second at most 10 % fewer, each by the second's size; a measure that either third has no sample of, as the footprint where its `/status` polls failed, which the check notes, makes the level invalid; each of its twelve windows is read out with its first tokens at p50 and p99, decode gaps at p99, output tokens a second and requests by outcome; on average its Metal memory, that outside the KV pool's allocation and the state buffers, which a leak of Metal memory grows, and that outside the governor's accounts, its footprint outside Metal memory and its cached states, their share of the cache's bytes and the KV tokens each; and its memory pressure at its highest |
| First token | no answered request (G8 judges unanswered ones) waited for its first token more than 1.5 times the prefill time, at the run's own rate, of the work the scheduler may put ahead of it: check.py's `first_token_waits` says what that work is; a starvation guard, not a speed check |

G8 applies to every scenario, G4 and G9 to `churn` and `load` runs, the
conversation gate to `agent`, `edit` and `drift` runs, Soak to `load` runs
with `--soak`, the others to churn runs, and the check of an `agent`,
`edit`, `drift` or `load` run notes what it measured. That of a `churn` or
`load` run notes for each server, beside its gap target, the decode gaps past G
the server counted from its first sample to its last, by the cause it gave each
(`metrics.decode_gap_causes`).

Copy a tree to another Mac by content (`rsync --checksum`): `git archive`
leaves `dev/tests` and `dev/benchmarks` out (`.gitattributes`), and a copy
that keeps the files' old times leaves make running stale binaries. For a
gate, delete the test binary before building it and record the commit, an
empty `git status --porcelain`, the binary's SHA-256 and its test count.
