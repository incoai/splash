# Internals

[The tour](tour.md) follows one request and one start through the code and
explains its words. This page is for someone who changes the engine: the shape
of each part, the rules that hold between parts, and the reasons for choices
that look odd.

## Code and API boundaries

The code has five layers, each depending only on those below it ([engineering
rules](../CONTRIBUTING.md#engineering-rules)), and `make architecture-check`
holds them to it:

- `server/`, `install/` and `app/`: the HTTP APIs, chat templates and streaming;
  the launcher and the installation of models; the desktop app. They reach the
  engine through the wire protocol alone, and nothing in the server branches on
  a client's name or version.
- `runtime/engine/`: scheduling, memory admission, the prefix cache and the wire
  protocol.
- `runtime/model/`: the target, the draft, the vision towers and the loading of
  their weights.
- `runtime/ops/`: the operators and the choice of their kernels. `runtime/ane/`
  is the Neural Engine's client, on the private AppleNeuralEngine framework.
- `runtime/metal/`: the Metal backend, the kernels and their ABI.

`dev/` holds the tests, the benchmarks and the build and release tools.

In `server/`, `server.py` owns HTTP and startup, and one table, `ROUTES`, names
each endpoint's handler and error shape. Each API has one module in `dialects/`,
which holds its whole contract: how its requests become Chat requests, its
complete and its streamed answers, and its errors. No dialect imports another;
what they share lies beside them. One parser (`output.py`) reads generated text
for streamed and complete answers alike, so the two differ only where a streamed
call cannot be taken back ([tool calls](api.md#tool-calls)). A module imports
the others of its package relatively, and those that also run as scripts, such
as `install/launcher.py`, do so through a PEP 366 header. `serve_options.py`
defines once each option that `splash serve` and the server share. It imports
only the standard library, as the launcher parses the options before `.venv`
exists.

What the engine holds constant (the Metal command timeout, the latency window,
the checkpoint interval and the like), its clocks and its measurement of free
memory are parameters of the component that uses them: production keeps the
defaults, and tests set them. Durations are measured on `AwakeClock`, which
stops while the Mac sleeps; the standard library's steady clock and timed waits
count sleep, so `make architecture-check` refuses them.

## Installation

`install/upstream.py` installs a model from its Hub repository, and
`install/local.py` from files on disk. The result of both is an assembly: a
directory of links to the source files and to the metadata derived from a GGUF,
named by the digest of its record and never changed once published.
`assembly.py` lists what one holds. The other modules own one part each:
`hub.py` the Hub cache, its pins and downloads, `delta.py` the tensors a new
commit changed, `families.py` each family's draft, and `models.py` the
selections, the installation lock and the command line. The installer asks the
engine whether it can serve a model, so a checkout builds the engine before it
installs.

The assembly's `model.json` records the sources at their commits and each file's
path, size, modification time and digest. Every start checks all but the
digests. A selection link in the models root names the assembly that a model ID
and its options serve. A server holds a lock on its assembly while it runs; an
assembly that no selection links and no server holds is collected.

These rules keep installations safe from each other and from the Hub cache's own
tools:

- An installation resolves each source to a commit once and downloads by that
  commit, so an update of the repository cannot mix two revisions.
- It publishes atomically. If anything fails before that, the installed assembly
  starts.
- It pins its snapshots in the Hub cache (`refs/splash/<owner>/<commit>`), so
  that `hf cache prune` keeps them. The owner is a digest of the selection
  link's path, or of the assembly's while a server still holds a replaced one.
- `~/Library/Application Support/Splash/pin-owners` records each owner's link
  and its volume's UUID, for all models roots of the account. By it a removal
  tells a pin whose installation is gone, which it drops, from one on a disk
  that is not mounted, which it keeps.
- A removal or an update frees only files that no assembly of any known models
  root links. While one root or record cannot be read, no file of the Hub cache
  goes. An update also leaves whole a snapshot into which another tool has
  downloaded.
- While an installation downloads, an entry beside the assemblies, held as a
  server's is, names the files it is going to link, such as a draft that the
  cache has, so that a removal leaves them.
- Selection links are relative, and assemblies and metadata are known by their
  names, so the models root can be renamed or mounted elsewhere. A GGUF's
  assembly links its metadata by an absolute path, so it is built again at its
  next start there, without a download.

A start with a LoRA adapter or a local draft makes a second assembly from the
installed one, under a selection named `components-<assembly>`. It goes once no
installation uses the assembly it was made from.

### Which commit a start takes

`hub.Repository.resolve` alone decides whether a start asks the Hub
([revisions](server.md#revisions)):

- If the commit is the installed one, the assembly's files are checked and the
  model starts. It is assembled again first, from the snapshots it links, if its
  draft's repository moved or this release derives the GGUF metadata otherwise,
  and from the Hub's listing if it serves text only and this release reads
  towers of its family that the last attempt did not.
- If the commit is new, only what changed is downloaded: whole files, or single
  tensors of a GGUF or safetensors file that another cached commit holds.
- If the Hub does not answer, or the new commit cannot be installed, the
  installed assembly starts and a line gives the reason.
- With `--offline` an installed model starts without a request. With a 40-hex
  `--revision` it does too, unless it may still lack its tower.

A missing or damaged assembly is built again. Without the Hub it is built from
the cached snapshot of the commit that the installation or the Hub cache records
for the revision. Downloads by commit record no branch, so Splash writes
`refs/main` itself, once the files are there: a snapshot folder alone does not
show that a download finished. `install/cached.py` uses the same path to
install, for the app, every model the Hub cache already holds whole.

### Downloads

Over Xet, `hub._fetch` has huggingface_hub fetch one file at a time, as four at
once can make the Hub answer 429. Where Xet fails or crawls (`hub._XetWatch`),
the partial files are removed and the rest of the process downloads over HTTPS,
except for files over 50 GB, which only Xet brings.

huggingface_hub's own threads finish their files before they let an interrupt
through. The download therefore runs on a thread that the installer can abandon
(`hub._interruptible`), so that Ctrl+C or SIGTERM ends it at once. The partial
files this leaves are removed by the repository's next download or the app's
next launch.

The app and the launcher read the installer's results as JSON lines on stdout:
`download` with the bytes done and the total, `prepared` with an outcome,
`component` with the path of a fetched LoRA or draft, `removed` with the bytes
freed, and `error` with a kind, which the app words, and a message. This is an
interface between Splash's own programs, not a public one.

A launcher that runs without writing bytecode passes this on to everything it
starts, as bytecode inside a signed app would break its signature. A packaged
launcher also sets `PYTHONNOUSERSITE=1` for the server, since the bundled Python
would read the user's packages ahead of its own; the agents it launches do not
inherit that.

## Weight loading

Every start writes a model's tensors from their source files into weight images:
Metal buffers, one for each layer and others for the token table, the head, the
draft and the vision tower, laid out as the kernels read them. No copy of a
prepared model stays on disk. Target and draft images hold their weights as the
block planes of the GGUF kernels (`MDGG0001`) whatever the source was, so there
is one set of kernels for all sources. A vision tower keeps the BF16 layout of
its encoder, with the projections its source quantizes as such planes.

A source has a loader, which checks its metadata and plans the images, and a
writer, which writes them:

| Source | Loader | Planned by |
| --- | --- | --- |
| GGUF target | `GgufTargetLoader` | `GgufImage.cpp` |
| safetensors target | `SafetensorsTargetLoader` | `SafetensorsImage.cpp` |
| draft | `DraftCheckpointLoader` | `DraftCheckpoint.cpp` |
| vision tower | `VisionLoader` | `VisionLoader.cpp` |

`GgufPreparation` writes the first three and `VisionPreparation` the last. All
loaders run before the first image is written, so a bad file fails the start
early. A family whose layer images are not one for each layer, such as Inkling
2, whose steps run its 24 weight layers twice, plans through its own
`ggufTargetPlan`. [Models](models.md) gives the formats that load and what each
becomes.

### What loading may round

Loading keeps the source's values. These are the exceptions, and a new one needs
a reason as good:

- `--weights auto` loads 16-bit projections, experts and heads as Q8_0. The
  default, `original`, keeps them. Under both, 16-bit experts that MXFP8 holds
  exactly load as MXFP8, and F32 rows that BF16 holds exactly as BF16.
  `gguf::weightForm` is the one rule for all of this.
- Values that a kernel reads unquantized (GDN alpha and beta of two formats, a
  quantized shared-expert gate) are decoded to F32 as GGML decodes them.
- Some values are computed and rounded once: the GDN decay of a safetensors
  target, norm weights stored as `w` for a norm that multiplies by `1 + w`, Muse
  Glimmer's final norm, which takes in the logits' multiplier, and an expert's
  global scale.
- MLX's F16 scales and biases become the nearest BF16, as do the entries of a
  quantized position table. Muse Glimmer's packed token table rounds the minimum
  of each group to a Q4_K block's.
- The draft's BF16 projections are quantized to 4 bits in groups of 64, as MLX
  does.

Any other tensor that a kernel reads as BF16 must be exactly representable in
it; otherwise loading fails and names the tensor. The hashes in
`dev/tests/fixtures/weight-goldens/` fail the tests when a byte of an image
changes; the README beside them says how to update them.

### Writing the images

A writer writes every byte of its image, padding included, as a new buffer's
contents are undefined. Memory during a load is the images plus a little
staging: 4 MiB a thread, and two buffers of 32 MiB, one of which the GPU repacks
into planes (`gguf_repack`) while the next chunk is read into the other. Sources
are read uncached (`F_NOCACHE`), so that the page cache keeps no second copy of
the model, and in whole pages, because an uncached read that starts inside a
page goes through the cache after all. After each image the writer checks that
no source was written since it was opened, so a file replaced in place fails the
load instead of mixing two versions.

An image's record names what it was written from by the digest of the assembly's
`model.json`. The fingerprints in `/status` cover it, and so models of the same
layout from different sources never share one.

### Planning before the load

The memory plan needs the formats of the weights, which decide the sizes of the
arenas, before any weight is loaded. `model::plannedTarget` gets them by running
the same loader and readers over images that only reserve their size and hold
the bytes their readers parse. The start then refuses, before it reads the
weights, a model that cannot fit the budget with one lane, and a `--max-context`
that the plan cannot hold. Where weights stream or KV goes to the SSD, the
context is only checked after the load, as it depends on the size of the stores.

### Idle release and restore

After `--idle-release` without a request, the engine frees the images, the step
scratch (the arenas, which hold nothing between requests), the expert store and
the Neural Engine program. Views of released memory stay valid handles, and a
command that uses one fails. The engine gives back the prefix cache too, after
writing it to the SSD cache where that takes writes ([memory
rules](#memory-rules)).

The next request waits while `ReleasableMemory` restores all of it in that
order:

- The engine takes back one image a tick and writes it on another thread, so the
  loop keeps answering. This matters because the server stops an engine that is
  silent for 30 s, and one image can be 28.8 GB. While an image is written,
  which may use the backend, the engine only ends requests at their deadlines.
- The images' memory is admitted as memory that waiting requests need, so
  neither the host's margins nor macOS's warning refuses it. Critical pressure
  does.
- A refused image is tried again every tick. Each request waits for it on its
  own clock and fails with `resource_timeout` after 30 s without progress. Once
  no request waits, a refusal ends the restore and frees what it wrote.
- The expert store comes back after the scratch, and at its floor, so that its
  growth never takes memory that every step needs.
- Any other failure, such as a source that changed, stops the engine, and the
  server starts it again.

### Explicit weights release

`POST /v1/memory/release` runs the same release at once, whatever
`--idle-release` says, for a Mac shared with other memory-heavy work. The server
sends a `ReleaseRequest` frame. The engine releases if it holds no request and
restores nothing, and answers with its status either way; from
`weights.released` and `weights.restoring` the server chooses between `200` and
`409 engine_busy`. The [API](api.md#endpoints) lists the answers.

### Targets

Every family's target is a `QwenTarget`: a class that holds the blocks the
families share (the checks and plans of a step, the GDN and attention mixers,
dense and MoE FFNs, the draft's captures, the head). `Qwen3_5Target`, which also
runs Flint, `Qwen4ExpTarget`, `NemoChonkTarget`, `Inkling2LoopTarget` and
`MuseGlimmerTarget` compose them into a layer loop. What a family changes in a
shared block is a value of its layout (`QwenTargetDimensions`), which the block
reads; blocks do not branch on the family. Sliding windows, layers without RoPE,
attention sinks, the router and the shared expert's slices are such values.

A new size of an architecture is one more value in `model::kFamilies`, with its
draft in `FAMILIES` (`install/families.py`). A GDN or attention shape that no
family had also needs its kernel instances and a row among the compiled shapes in
`ops/GDN.cpp` or `ops/PagedAttention.cpp`. The kernel tests take every family's
shapes from that list.

The weights of every source reach the operators in the same types (`Projection`,
`BlockMoeWeights`, `EmbeddingWeights`), read by `BlockTargetFormat`. The one
trace of the container left is the order of the value heads in the GDN's output
projection: llama.cpp's tiled or MLX's grouped.

Inkling 2 is the family that shares least. Its layout lists the 48 layers that
its steps run, each a layer application with a weight layer, and its target runs
operators of its own:

- `ops::BlockResidualMix` mixes the states of earlier applications. A
  threadgroup takes a row and a thread four columns, so that a state is read
  once for the row's three passes. The mix leaves the message gates only
  coefficients, and they mix the messages again from the states: the messages
  themselves, in fp32, would be four times the states' bytes.
- `ops::MessageGate` picks its kernels and splits by the gated rows of the whole
  step, so a lane's gates may add their sums in another order when lanes join
  its step.
- A decode step runs a convolution inside the dispatch that makes its input (the
  MoE combine, the FFN mix), which saves a dispatch a layer. The bits are those
  of the two dispatches run apart, which a prompt chunk still runs.

Its draft reads each row as the draft's producer captured it
(`DraftReads::LayerInputs`): the target captures, at an id the draft reads, the
rows passed into that application, its block residual's partial sum before it, and
at id 48 the rows that the head reads.

## Kernels

A tensor keeps the format it was loaded in, and the kernels decode it as they
multiply. Norms, the GDN's decay, alpha and beta, and the gate of the shared
expert run in fp32, as in llama.cpp. So does the MoE router, whatever format its
checkpoint holds it in: its scores pick the experts, so it stays off the block
tiles, which round weights to half.

### How a command runs

A prompt chunk and a decode step run through the same layer loop
(`QwenTarget::addPrefill`) and the same operators. A decode step passes the
chunk its own buffers (`QwenTargetDecodeBuffers`), and its lanes take the place
of the chunk's sequences. It differs where the work does: its GDN layers advance
each lane along a tree of rows, the head runs over every row, and it takes no
share of the Neural Engine.

The host fixes how many rows a decode step holds before it encodes it, by the
measured cost of steps and each lane's chances ([the rows of a
step](#the-rows-of-a-step)). Which rows these are, and how many each lane gets,
only the draft's selector knows, on the GPU. It writes a layout, a
`SplashLaneRows` for each lane, and every operator that works by lane reads that.
On the host a lane has only a cap, 8 or 16 rows, which sizes grids and scratch.
Rows that belong to no lane are computed by the projections but never selected,
attended, routed or retained.

A lane's rows form a tree (`metal/abi/VerifyTree.h`): the anchor, and proposals
that each follow a parent. A row takes the position of the anchor plus its
depth, and attends the history and its own ancestors. K/V and the GDN's tape are
written at the row's place in the block, so siblings never collide. Once rows
are accepted, `PagedAttention::addPathCommit` moves the path's K/V to the slots
of their depths, and the lane's next step folds the path from the tape into the
GDN state. A state therefore has two cells, one that a step reads and one that
it writes, each with a tape.

In a prompt's last layer only the last row of each sequence is read, so only
those rows go on past its attention (`QwenTarget::planOutputRows`). Every row
still writes its K/V. A MoE target's read rows then share their experts with
fewer rows than in a whole chunk, and so differ from a whole chunk's by rounding
(a KL of about 1e-8, at most 7e-6 on Qwen4-35B-A3B). Mistral 5's draft reads the last
layer, so there this holds in the chunks from which it captures no row, whose rows before
the last only advance the state of the layer's delta product.

### Which bits may change

These rules say when a row's result may depend on what runs beside it. A change
to a kernel or a plan must keep them.

- On one tile with one split, a row's bits never depend on the other rows.
  Kernels that share work between rows or projections (fused projections, gate
  and up in one pass, chained expert passes, shared stages, any order of walking
  a grid) write the bits of the work done apart.
- The tile and its splits follow the rows of the command, and each adds its
  products in its own order. So a greedy answer can change with the requests
  batched beside it.
- An expert's tile of one or two rows sums in another order than a fuller one.
  So a MoE row also depends on how many rows of the step share its expert.
- Under `--verify-rows auto` the number of rows follows costs measured on this
  Mac and what earlier requests accepted, so two runs of one request can differ.
  `--verify-rows all` removes that, and comparisons between builds must use it.
- A value that is not finite makes only its own row's result not finite, so that
  a broken lane fails alone. INT8 codes would hide it; their scale becomes NaN
  instead.

### Tests of the kernels

The Metal tests run under shader validation (`MTL_SHADER_VALIDATION=1`), which
checks each access against its buffer. It also changes the code: on macOS 27 it
loses values that a lane holds in registers or in arrays of its own, so sums
come out zero or a whole row group wrong. No released kernel does this without
validation. Some kernels therefore have shapes that only validation asks for,
each noted where it is, and a few results are judged in a plain run alone: tiles
that `test::validationKeeps` leaves out, and the attention of a prompt chunk's
pairs of rows. When a validated test fails, run it alone and then without
validation; a failure that only validation shows changes no arithmetic. One of
these shapes is a rule for new kernels: nothing that takes the running sums of a
`matmul2d` may stay a function call. A trial kernel that stored its sums through
a call lost them on M5 GPUs even in plain runs.

Bit equality is checked without validation (the `bitwise` sections that
`make test-engine-metal` runs). It holds for the compiler and GPUs that were
tested, and is no guarantee for others.

### The GDN scan

A prompt's scan carries an fp32 state of 128 x 128 for each value head through
the rows. Row by row this is four passes over the state for each row. A run of
at least 32 rows, and at least one for each GPU core, scans in blocks of 16
instead (`metal/abi/GDN.h`): one matrix product gives what all rows of the block
read of the state before it, small coefficients solve what they read of each
other, and a second product adds their updates. Apple10 and Apple11 run the
products on the neural accelerators, with each fp32 operand as two halves;
Apple9 runs them on the ALUs. A block starts again after each state that is
captured inside a chunk, so where states are captured changes the rounding.

A query and a key are divided by the root of their squares' sum plus 1e-6, and
the decay is `exp(-A softplus(a + dt))` in fp32, as in the publisher's code. The
normed queries and keys count in fp32 too, though the products read bf16: each
is a row of bf16 values times one number, so the kernels multiply the row, scaled
by a power of two, which rounds nothing, and take the rest of the number together
with the token's decay and write gate (`GdnLength`).

The two scans round differently. The scan in blocks drifts less where a decay is
just under one. On the other hand, a value that a block writes over stays in the
state to about 2^-24 of its size until the next block. `gdn-metal` holds the
block scan to the row scan's error and to bounds for this.

A decode step reads the state before its block and carries each row's query up
its path, so it stores no state for each row. Only chains of up to four rows
advance the state row by row.

### Kernel selection

Three pieces choose every kernel, and nothing in the engine or the models
branches on the GPU:

- `DeviceCapabilities` names the device's class and its cores. Apple9 is M3 and
  M4, Apple10 is M5, and Apple11 is M6. From Apple10 on each core has a neural
  accelerator.
- `KernelCalibration` holds every measured constant as data, a row for each
  class and sometimes for a range of cores, with the reason beside it.
- `KernelSelection` holds one rule for each family of operators over that row.
  `Linear` and `ExecutionPlans` plan through them.

A class also says which elements of a `matmul2d` each SIMD lane holds
(`MatmulLanes`). Most tiles rely on this, although Apple calls the layout
implementation defined and no start checks it. A macOS that changed it would
give wrong answers without an error, so run `make test-engine-metal` first on
every new macOS and GPU family.

One setting joins the measured row: whether activations may be rounded to int8
(`Int8Activations`, from `--activations`). A family sets its default in its
layout. The setting also holds the residual streams of hyper-connected targets
in bf16 rather than fp32, where the GPU has int8 prefill at all.

`kernel-selection` compares every plan of every family on nineteen devices with
a golden file, as one hash for each group of plans. After a change of a rule,
the groups that differ show what it touched, and `--dump DIR` writes the plans
in full.

#### Projections

| Rows of the command | Apple10, Apple11 | Apple9 |
| --- | --- | --- |
| 1 or 2 | column tile | column tile |
| 3 to 32 | matrix tile | register tile; staged tile for F16 and formats decoded by lookups |
| 33 to 192 | prefill tile if its row groups fill the GPU, else matrix tile | staged tile; prefill tile where it stores no more rows |
| more | the same | prefill tile |
| more than 64 of a prompt, with int8 activations | [int8 prefill tile](#int8-activation-prefill) for the formats it takes | never |

A projection takes the int8 tile only if every segment's format does, except by segment
(`Projection::int8BySegment`: Mistral 5's attention), where past 128 rows the others run the
bf16 tile. One whose publisher keeps its inputs in bf16 never does (`Projection::bf16Inputs`:
Mistral 5's delta products and the projections around its experts).

Two groups of formats go their own way: rotated PQ2_0 ([rotated
projections](#rotated-projections)) and [oQh](#oqh-tiles). A family trained with
int8 inputs (Muse Glimmer, `QwenTargetDimensions::int8EveryStep`) rounds in
every step, decode included. Apart from these, a decode step rounds nothing
here, whatever its rows, so that no request's answer is rounded because others
share its step. A draft's own layers stay in bf16.

#### Attention

Dense attention runs a sequence's rows in tiles or, on Apple10 and Apple11, a
prompt's in parts of 32 rows ([target attention](#target-attention)). Each tile
or part divides the history among splits, whose partial sums a reduce combines.
The number of splits comes from costs fitted on each class
(`AttentionPlanning.hpp`): enough to fill the threadgroups that the GPU keeps
resident, without a short last wave. A prompt's sequences in tiles choose as if
each ran alone. One of more than 1,024 rows runs them in two dispatches, as one
lists too few splits for two a tile. A decode step's lanes share the GPU, and
the host does not know their rows, so the device chooses
(`PagedAttention::addStepSplits`): against splits that each lane chose alone
this took 15 to 34% off a layer. A lane's sums therefore follow its step's
lanes.

Histories longer than the GPU's caches are read in passes of `chunkPassBytes`,
so that all parts read a stretch while it is cached. INT8 pages are scored with
INT8 queries once a split reads enough pages to repay their quantization, one
choice for the whole command, and never on Apple9.

A vision tower's attention runs in dispatches of as many heads as have their
threadgroups on the GPU at once (`kWaveThreadgroups` in `DenseAttention.cpp`): those
read the same keys and values together, where a later wave's would read others. On
Apple11 a projection whose weights outgrow what the caches keep from one tile of rows
to the next is split into ones that fit (`DenseTileCalibration`), to the same bits.

### Warmup and pipelines

Metal compiles a kernel's pipeline when a command first names it, while the
serving loop waits. That takes milliseconds with a warm shader cache and seconds
with a cold one, after an install or an update of macOS. So before Ready the
start creates the pipelines of every command that serving runs, and it runs only
one command of each kind (`ServingRuntime::requireWarmup`):

- Prefill: one chunk of the most rows, and one of the fewest rows of each class
  of chunks that has kernels of its own (`ExecutionPlans::prefillRowClasses`).
  Only the first runs, and of it only the first layers, unless the Neural
  Engine's set-up needs the time of all.
- Decode: one cycle of one lane, and of each lane count whose step costs the
  start measures. The other widths only create their pipelines.
- The restore of a cached state, where memory holds one beside a lane.
- The variants that depend on the history, for the longest history the model
  serves, without running them.

A new choice of kernel by rows must be covered here. Either it has one
threshold, which the smallest and the largest chunk straddle, or it adds a class
to `prefillRowClasses` or `decodeRowClasses`, or its operator names the other
kernel to the graph (`CommandGraph::alternate`). `kernel-selection` checks this
for all chunks on all its devices. What a class misses compiles while a request
waits; the log names each such pipeline, and
`metal.pipelines_created_while_serving` counts them.

A command's new pipelines compile together, at most four at once, as each
compilation holds memory of its own. The start reports its warm-up in steps,
which the console and the app show. The first start after an update can take
minutes: 145 s for Flint on an M5 Pro, where later ones take 14 s.

### GGUF tiles

These tiles of `LinearTile` run every quantized projection:

- The column tile computes one column a lane in registers, for one or two rows.
- The matrix tile multiplies fragments of 16 rows with `matmul2d` and decodes
  the weights into registers, with no barrier in its walk of the inputs. A plan
  costs the fragments that its rows fill.
- The register tile feeds the codes themselves to 8 x 8 matrix operations, over
  a table of the activations. The kernel that produces the input writes this
  table beside its rows (`_table16` in the kernel names).
- The staged tile decodes weights into threadgroup memory. Its int8 form runs
  rotated PQ2_0 on Apple10.
- The prefill tile does the same for groups of 48 rows, so a weight is decoded
  once for all of them. Where a format of 8 bits or more asks for more than the
  memory delivers, 128 rows share one stage. Up to 128 rows, one dispatch runs
  the segments of up to three formats, which leaves fewer cores idle. A longer
  chunk runs one dispatch a format: macOS 27.3 compiles the kernel of several to
  code that takes 12 to 28% longer on an M6.

Except for the bf16 prefill tile, a tile may split the inputs of a projection
among threadgroups when its grid would leave cores idle. The last partition to
finish adds the partial sums (`kernels/common/split_reduce.h`). Every thread
fences before its threadgroup counts itself as arrived, and again before it
reads: a barrier orders memory for its own threadgroup alone.

A projection may hold several tensors (`QuantizedSegment`), each in its own
format. They run in one dispatch where the tile allows it, as a dispatch costs
about 0.045 ms however little it does. A pipeline compiles only the formats that
its projections use, given as function constants.

A head of 8-bit codes is stored in split planes where decode steps run the
matrix tile: the leading 5 bits of all codes, then the last 3. When a step needs
only its greatest logits (greedy or top-k, no mask, no penalty),
`Linear::addRankedHead` reads the leading bits first. The norm of the missing
bits times the norm of the input bounds how far each logit can be off, so only
tiles that could still reach the ranks read whole codes. Every logit at or above
the last floor is the exact one, and the sampler counts none below it. Starts of
many lanes keep the head whole, since past 32 rows the split planes take longer.

`metal/abi/QuantFormat.h` lists the formats and `kernels/common/quant_formats.h`
decodes them. The tables and the decoding follow llama.cpp, whose notice
`THIRD_PARTY_NOTICES` keeps.

#### Experts

Each row routes to the top experts of its router, and also to the slices of the
shared expert, which run as experts of the same width
(`ops::kCompiledMoeRoutings`). A grouping kernel sorts a step's routes by expert
into tiles and writes the grid of the two expert passes, gate/up and down, which
are dispatched indirectly. The passes find an expert through the block's slot
table, in the weights' image or, where experts stream, in the chunks of the
[expert store](server.md#streamed-experts). A streamed block's passes run over the
experts in memory beside the load of the others, then over those it brought.

Mistral 5's routed experts read the streams from before the layer's mixer. So a
decode step runs two chains side by side (`CommandGraph::pair`): the routing and the
experts, and the mixer with the shared expert. The GPU starts a dispatch's
threadgroups once all of the one before it have started, so the larger of two goes
first and the other fills the cores it leaves idle. A cycle takes 7% less time on an
M5 Max with one lane, 5% with four; with streamed experts, where only the passes
beside the load are paired, about 2%. Such a command takes a concurrent encoder,
whose barriers cost 0.3 us more each than the serial one's. Qwen4 would lose by it,
as nearly each of its dispatches reads what the one before it wrote.

On Apple10 and Apple11 the passes run on the matrix tile and read the step's
rows in place, each row through its route. That needs no copy of the routed
rows, which took 75 MB of scratch for a chunk of 2,048 rows of the 35B instead
of 2. On Apple9, and for oQh experts, the passes run on the staged tile, over
rows gathered by expert, except that a small step reads them in place too.

Beside the sums of 32 rows, a lane of the matrix tile is faster the fewer values
it holds. So there it looks a group of the IQ1, IQ2 and IQ3_XXS formats up twice,
once for each half of its inputs, and multiplies all rows at once. Up to 16 rows
it looks the group up once: a second time made decode steps of 8 and 16 rows
slower.

In small steps both passes of gated experts run in one dispatch, unless they stream: a
down threadgroup waits on a counter for its tile's gate/up threadgroups, for a
bounded time, and otherwise leaves its work to the last of them. The rows they
hand over go through `coherent(device)` pointers, because on a GPU of two dies a
plain pointer reads stale values.

#### Float projections

The router, GDN alpha and beta and the block indexer run in
`kernels/shared/gguf_float.metal`, which reads any format, each weight as its
exact fp32 value, and writes fp32. On the neural accelerators, which take no
fp32 operand, a weight enters as up to three bf16 parts that sum to it exactly,
so both tiles round only in the fp32 sums. `selectFloatPlan` takes the
accelerators where the grid is wide enough.

#### Rotated projections

A projection with a rotation (Ternary-Bonsai's PQ2_0) rotates its input once,
and all its quantized segments read that. In int8 activations on Apple10 the
rotation writes int8 rows with a scale for each block, over which it spreads a
row's values evenly.

All int8 activations are rounded by one rule,
`kernels/common/int8_activations.h`: the largest magnitude of a block becomes
127, or 255 between the passes of experts without a gate, whose rows are never
negative. The tests' references compute the same codes.

#### oQh tiles

oQh weights are decoded 64 inputs of 16 columns at a time
(`trellis_strip_sums`), on tiles of their own on every GPU: a matrix tile up to
64 rows and a prefill tile of 64 rows past them. On Apple9, whose lanes do not
hold runs of four inputs, the decoded weights are staged in threadgroup memory.

#### Tests and benchmarks

The CPU reference (`dev/tests/engine/GgufFormatReference.hpp`) is held to golden
hashes of GGML's own decoding. The Metal tests build on it: `gguf-preparation`
checks the planes, `gguf-dequant` the decoders, `gguf-projection` every tile in
every format and split, `gguf-moe` the experts and `expert-store` the streamed
ones. `SPLASH_TEST_FORMATS=NAME,...` runs a test for some formats alone.

`make benchmark-gguf-projection GGUF_PROJECTION_ARGS='q4k 5120 8192'` and
`make benchmark-gguf-moe` time single layers with cold weights on each tile and
mark the one that the device's plan takes. The constants of the calibration come
from them.

### Target attention

Attention runs once a layer for all sequences of a command: one projection for
queries and keys, then a split and a reduce. The projection also stores each
row's key and value in its page slot, through the sequence's page table, so
attention reads all K/V, the command's own included, from the pages. The kernels
are compiled for the page formats and for the geometries in
`kCompiledAttention`; a layer's variant says whether its queries are rotated and
whether it reads a sliding window.

On Apple10 and Apple11 a prompt runs in parts of 32 rows, each row for the query
heads of one KV head (`kernels/common/chunk_attention_tile.h`). Each simdgroup
of a part scores one page and all of them add the step's pages to the output, so
that the accelerators multiply whole pages. A layer of the 27B took 115 ms so
for 2,048 rows after 128K tokens, against 189 in tiles of 8 rows. Decode lanes
run in such parts too once they read enough pages.

Attention sinks are added to the softmax in the reduce, as a key without a
value. The reduce writes the input of the output projection itself, with the
output gate applied and the register tile's table where that is read.

`attention-variants` and `paged-attention-plan` test all of this; the second
takes minutes for a geometry, and the name of a section after its library runs
that alone. `make benchmark-attention-sweep` times layers over lengths of
history.

### Int8-activation prefill

Apple10 and Apple11 multiply int8 at twice their bf16 rate. With int8
activations, a prompt chunk of more than 64 rows therefore runs
`LinearTile::GgufPrefillInt8`. The activations round, and of the weights only
the mins of Q4_K and Q5_K, with the sums of coded inputs that they multiply: to
fp16 here, the sums to bf16 in an expert's pass. A projection takes this tile if
it has at least 512 inputs and outputs and all its formats are listed for the
tile.

Three lists in `metal/abi/QuantFormat.h` compile the kernels and are the planner's rule
(`quant_prefill_int8_inputs`): MLX affine 4- and 5-bit in groups of 64 (`af4g64`, `af5g64`) and Q4_K of
one scale and zero point a block (Muse Glimmer's INT4), whose codes a simdgroup reads from the planes, Q8_0 and
`af8g64`, whose codes are whole bytes there, and Q4_K, Q5_K, IQ2_XXS, IQ3_XXS, IQ3_S, IQ4_XS and IQ4_NL, on Apple11
also IQ2_XS, IQ2_S and NVFP4, whose codes a threadgroup [looks up](#looked-up-codes) for all of its row tiles.

First `gguf_prefill_int8_quantize` writes each 64-input group of each row as int8 codes with a scale of its own, so an
outlier costs precision only among its own inputs. Then the GEMM (`gguf_prefill_int8_<format>_<e>`,
at every epilogue one dispatch per format over its segments) feeds the weights' 4- or 5-bit codes straight from
the planes into int8 `matmul2d` fragments and folds each group's affine correction once in fp32. A SwiGLU's up takes
the codes of its gate.

A tile is 32 rows by 32 columns. `af4g64` loads each group's scale and zero point with the group's codes: loaded at the
group's fold they were a second round trip to memory every group, the
largest part of what the tile lost to a plain int8 GEMM. `af5g64` and the MoE experts' passes below keep loading
them at the fold, where holding them over the matmuls took more time.

Threadgroups take several row tiles of a column before the next column, so that
a column's weights stream once for all of them while their activations stay
cached (`ops::int8PrefillWalk`). Other rules of the plan (stacks of row tiles,
teams of simdgroups, the shape of the grid) keep cores busy on short chunks;
`KernelSelection.hpp` states them, and none changes a bit except the K splits of
the teams.

A row's result depends on how many rows its chunk has, those of the lanes beside
it included, but not on their values. A DFlash2 draft prefills on the bf16
tiles, since it gains nothing here and its context projection would set the size
of the scratch.

Muse Glimmer, which rounds in every step, runs up to 32 rows on the matrix
tile's int8 form (`LinearTile::GgufMatrixInt8`).

#### Looked-up codes

The IQ formats and NVFP4 hold indices of grid entries or codebook values, whose
int8 products are exact. A simdgroup has no time to look up the codes for its
own 32 rows. So a threadgroup of up to eight row tiles shares the work: its
simdgroups look up 256 inputs together into one of two stages in threadgroup
memory while their products run from the other
(`kernels/common/gguf_prefill_int8_stage.h`). A chunk with fewer than 24 tiles
of 32 rows by 32 columns for each core keeps the bf16 tiles, as cores would
idle.

A product's sums are converted, scaled and added in fp32, a fold. Where a scale covers
only 16 inputs (IQ2_XS, IQ2_S, NVFP4) both products of 32 inputs start before either's
sums are read, for one fold. For the IQ2 formats that pays on Apple11 alone.

NVFP4 on Apple10, and Q3_K and Q2_K everywhere, keep the bf16 tile, though int8 took 9%
and 21-45% less time. With them in int8, `auto` moved Qwen3.8-27B's next tokens 1.8 times
as far from `bf16` as another cut of a bf16 prefill does, against 1.0 without (NVFP4), and
2.6 times against 2.0 (Q3_K and Q2_K, in UD-IQ3_XXS). Apple11 takes NVFP4 in int8, where
this was not measured.

A MoE target's experts take int8 rows too, in chunks that give each expert
enough routes (`ops::moeInt8Routes`), pass by pass as the formats allow. The
chunk's rows are rounded once for all experts (`kernels/shared/moe_int8.metal`).

Experts without a gate (Mistral 5's) choose for each pass, by its format. In IQ1_S and
IQ1_M a weight and its group's scale make a whole byte. A pass over them takes int8
rows, rounds no weight, and folds once in 256 inputs
(`kernels/common/moe_int8_blocks.h`). In IQ3_S, IQ3_XXS and IQ2_XXS the grid alone is
whole bytes, and a pass scales its sums for every 32 inputs in fp32
(`kernels/common/moe_int8_groups.h`). In every other format a pass runs in bf16. The up
pass, in int8 or bf16, codes its outputs where the down pass takes int8 rows; they are
never negative and count from 0 to 255. The registers a tile holds limit its speed:
tiles of more than 32 rows take longer.

On Qwen4-35B-A3B UD-Q4_K_M the experts add no rounding that shows: `auto` moves the next token 1.20 times as far as another
cut of a bf16 prefill does (KL), 1.21 times with the experts in bf16, and on Qwen3.6-35B-A3B UD-Q4_K_M about 1.4 times
(19 prompts of up to 6.4K tokens). Flint's and Qwen3.8-Flash-Next's were measured with the rest of
[`auto`](#auto-against-bf16), Qwen3.5-122B-A10B's not. MLX's 4-bit experts: against
1.7.0, whose dense projections already round, the next-token KL is 1.3e-3, the most likely token the same at every
prefix.

#### `auto` against `bf16`

What `auto` moves against bf16 ([activation precision](server.md#activation-precision)): over 24 prompts of 340 to 30K
tokens the true tokens stay as likely on Qwen4-35B-A3B UD-Q4_K_M (NLL +0.003 +- 0.007, 1.35 times the KL of another cut
of a bf16 prefill), as in answers after 16K to 98K (-0.0015 +- 0.002 over 117 windows of 512 tokens, 1.17 times), there
on its MLX 4-bit and UD-Q2_K_XL files too (-0.0021 +- 0.0024, 1.19 times, and -0.0003 +- 0.0016, 1.23 times) and on its
UD-IQ2_M after 4K to 24K (-0.0006 +- 0.002 over 60, 1.18 times); on Qwen3.8-Flash-Next UD-Q2_K_XL, which runs the experts
of 22 of its 48 layers in INT8, after 4K to 24K (-0.0006 +- 0.0036 over 66, 1.14 times); on Flint UD-Q4_K_XL after 4K to
49K (+0.0014 +- 0.0079 over 117, 1.26 times); and on Muse Glimmer INT4-Q4_K (+0.0006 +- 0.0047),
whose KL on the three of 14K to 30K is 2.0e-3 to 2.8e-2. Bf16's own KL in that table is of a prefill cut elsewhere, on
that GGUF one that ends 64 tokens sooner. On Muse Glimmer IQ3_XXS the median KL is 1.6e-3, bf16's own 0.6e-3, and the
NLL +0.005 +- 0.014. Rounding while the INT4 writes too takes the KL's geometric mean over 21 windows from 1.6e-3 to
2.3e-3, their mean staying 4.5e-3, and its mean over 56 requests of 90 to 230 tokens from 0.97e-3 to 1.66e-3 (NLL
+0.002 +- 0.005). A request that writes beside others then differs more from the same request alone, whose steps run
other tiles: a mean KL of 1.2e-3 over 588 rows of text, where `bf16` steps give 0.15e-3, but lies no further from `bf16`
than alone (1.6e-3 against 1.7e-3).

### LoRA updates

The [adapter loader](../runtime/model/LoraAdapter.cpp) packs the matrices of a
[LoRA adapter](models.md#lora-adapters) in BF16, divides the module's scale
between `A` and `B`, and pads the rank to a multiple of 32. Modules that the
image fuses share one update: the GDN's `in_proj_b` and `in_proj_a`, and Muse
Glimmer's `q_proj` and `gate_proj`. A module whose `A` or `B` is all zero is
checked and hashed but leaves its projection alone.

An updated projection runs its usual tile without its epilogue
(`LinearPlan::sums`), so that `W x` stays in fp32. `lora::addUpdate` computes
`t = A x`, adds `B t` in fp32, and only then applies the epilogue and rounds. A
gate/up pair with an update runs one after the other over the same scratch.

An update to a dense FFN keeps the dense FFNs on the GPU; other adapters leave
the [Neural Engine split](#neural-engine-prefill) alone. An update to the shared
expert of a MoE runs that expert once more as a dense FFN, and
`lora_shared_output` replaces its rows before the experts are combined. This
repeats some work on the layers with an update, but keeps adapters out of
routing, streaming and the expert kernels.

## Sparse attention

The attention layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B are sparse (QSA).
Once a history holds more than 512 complete blocks of 4 tokens, a row attends
the 512 blocks that its indexer ranks highest, and the tokens after its last
complete block. A layout declares this with `Reads::SelectedBlocks`. Such pages
store a block's values contiguously (`_vt` in the kernel names), as its keys
are; a dense page loop runs faster over values stored by dimension.

### The index

The indexer has four query heads and one key head. Each complete block has one
pooled bf16 key, in the index plane of its page's extent, apart from the page's
K/V. A page whose K/V goes to the SSD keeps its index in memory, so blocks can
still be ranked. The raw keys of up to three tokens of an unfinished block, the
pending keys, belong to the sequence's state, as no page holds a raw key.

A step projects its rows' indexer queries and keys, pools the blocks its rows
complete, scores every complete block for each row, and selects the best 512
into a bitmap by a radix select (`kernels/shared/block_indexer.metal`). The
scratch for this lies over the memory of the layer's mixer and FFN, which do not
run meanwhile (`QwenTargetScratchBytes::transient`).

For long prompts on Apple10 and Apple11 (`ExecutionPlans::indexerCodes`) the
ranking first scores by INT8 codes and then scores again, by the bf16 keys, only
the few hundred blocks near a row's threshold. The bound for "near" takes the
errors of the heads for independent, which they are not quite. On prompts of
128K tokens one row in 3,000 or more swaps one of its 512 blocks for another,
mostly between scores that tie. This holds under both values of `--activations`.

### Decode steps

A prompt's rows are final, so the blocks they complete go into the index at
once. A decode step's rows are a tree of which only one path stays, so nothing
enters the index until acceptance:

- A row that completes a block pools it from its own path's raw keys into a
  block key of its own.
- A row scores blocks before the anchor from the index, and blocks that its path
  completes from those block keys. Both run as the same matrix product, so a
  chain's rows select, bit for bit, what its tokens would select decoded one a
  step.
- Its bitmap names the blocks it reads. Inside the verify block, a mask keeps a
  row to its ancestors.
- After acceptance one commit writes the path's block keys into the index of
  every layer, and the new pending keys into the state.

### Attention over the selected blocks

Four rows attend through one list, the union of their blocks in block order,
with a mark for the rows that attend each (`PagedAttention::addBlockLists`). The
splits divide the list and mask each row's product. On Apple10 and Apple11 a
prompt chunk runs kernels of its own, in the form of a dense chunk's parts
(`kernels/common/sparse_chunk_tile.h`).

The union of four rows grows with the history, from 1.2 times a row's 512 blocks
at 2K tokens to 2.3 at 127K. So where pages are INT8 and a KV head has eight
query heads, a chunk that selects blocks shares a list between two rows only.
There the queries and weights are 16-bit integers, whose high and low bytes run
as INT8 products with exact sums. That rounds less than bf16 queries do, so
`--activations bf16` uses it too. Under `auto` the queries and weights are
8-bit, which halves the products.

`make benchmark-attention-sweep ATTENTION_SWEEP_ARGS='--shapes fn --qsa shared'`
times the sparse kernels, and `--qsa indexer` the indexer.

### Blocks on the SSD

A command reads K/V that left memory through its `model::SpilledKvReads` ([KV on
the SSD](server.md#kv-on-the-ssd)). In a decode step, a host step after each
layer's selection finds the listed blocks in the hot block cache
(`KvBlockCache`), reads the missing ones, and gives the attention a location for
each. In a prompt, `KvHistoryStream` stages one layer's pages at a time, and the
usual kernels run over the staging. A command none of whose requests has such a
page encodes as if spilling did not exist. A family declares its block size and
row counts in `model::SparseKvShape`, from which the memory plan sizes the
cache.

### Attention over selected tokens

Mistral 5's attention layers rank single tokens. `ops::TokenIndexer` gives each row a
query a head, one key and a weight a head, and scores a past token by the weighted sum
of its key's positive products with the queries. Queries and keys are INT8 under both
values of `--activations`. Among equal scores the lower position wins, so a row selects
the same tokens alone and in a tree. Up to 2,048 tokens all are attended; up to 6,144 a
row ranks all scores. Past that a token of every page gives a bound that some 3,600
tokens reach, and the row ranks only those; a row whose list comes out too short or too
long ranks every score instead, so the bound decides nothing but time.
`ops::TokenAttention` gathers the chosen tokens' K/V, one head that all query heads
read, and cuts a decode row's sum into the same parts whatever the step holds. A token's
slot, page and values are loads that wait for one another, so the products of a step
share the values' addresses.

## Delta product

`ops::DeltaProduct` (Mistral 5) is a linear attention whose state S, 64 x 128 a head,
takes three updates a token: S = d S once, then S += b (v - S k) k' for each; the token
reads S q after the last. A prompt runs in blocks of 16 tokens, three products and a
triangular solve of their 48 updates (`kernels/common/delta_blocks.h`). Blocks form a
chain, so four simdgroups share sixteen state rows and pass each other sums, and a
dispatch scans the run of tokens that the one before it solved while it solves the next
(`kernels/prefill/delta_product.metal`). The accelerators sum in fp32 and read each fp32
operand as the sum of two halves, as GDN's scan does; GPUs without accelerators run the
same blocks in fp32 (`delta_product_alu.metal`). A decode step writes its rows' updates
to a tape; a row takes those of its path in the tree, and the next step folds the
accepted rows into the state.

## Streams

`ops::StreamMix` runs a residual of several streams with constant weights: a sublayer
reads their weighted sum, and its output joins each stream, which keeps a part of
itself. Writes wait for the next layer's pass, so a layer stores the streams once. Where
a prompt's FFN takes int8 rows (`LinearPlan::int8Input`), the pass before it codes them as
it norms them and leaves out the bf16 ones. A prompt's streams are stored in bf16, as
Mistral keeps its own; a decode step keeps fp32, with which it is no slower. Over 52,000
positions of IQ3_XXS the bf16 did not move the loss by 0.001.

## Neural Engine prefill

For a dense target, a prompt's FFN can run on the GPU and the Neural Engine
(ANE) at once (`runtime/ops/AneFfn.cpp`). The FFN is split by intermediate
channel: the GPU runs the leading channels on its usual tiles, the ANE the rest,
and the GPU adds the two parts of the down projection. A dense target's mixers,
decode and the last layer of a prompt stay on the GPU, and so does the whole FFN
if a [LoRA adapter](#lora-updates) changes one of its projections. Where the
FFN's output passes a post norm (Muse Glimmer), the norm runs in the join, as it
needs the whole output. A MoE target gives the ANE its [mixers'
projections](#mixers-of-moe-targets) instead. Both are an `ops::AneSplit`, which
holds the programs, the hand-over, the breaker and the pause.

The ANE is driven through a private framework (`runtime/ane/Program.mm`), so
everything about it can be missing or can fail, and nothing may depend on it:
whatever goes wrong, the GPU runs the whole FFN.

### A split command

The ANE runs one program with int8 activations, which are rotated first, and
int8 weights. It has a function for every 128 rows from 512 up, as an evaluation
costs its function's rows whatever it is given. The GPU requantizes the ANE's
weights from the block planes one layer ahead, into two alternating sets of
surfaces, so the weights exist once more only for two layers.

A command of 1,024 rows or more runs as two steps, halves of its rows. While the
ANE runs one half's FFN, the GPU runs the other half's mixer. This is allowed
because a step's mixer needs only the K/V and state of earlier rows, which the
step before it wrote at the same layer. Commands of one step and of two each
have a share of their own, both within the one program: the ANE's channels lie
in descending order, so each share is a leading part of the same surfaces.

A shared event orders the ANE's evaluations between the GPU's packing and the
join. All evaluations of a command are queued when it is submitted. The ANE's
client takes at most 127 in flight, which limits a model to 128 layers in one
step or 64 in two (`AneFfn::fits`). Metal fails a buffer that waits more than 5
s for an event, so an evaluation gets 2 s.

### Mixers of MoE targets

The rows of an expert tile route apart, so the experts leave the ANE nothing to
split. Every mixer of a Qwen MoE target begins with one dense projection of all
rows, which the ANE takes whole (`runtime/ops/AneMixers.cpp`). Its layer waits
for it, so one chunk alone would leave the GPU waiting too. A command therefore
holds two chunks, the halves of its rows, at most 4,096, in whole attention
tiles, which take turns at each layer (`QwenTarget::addOverlappedLayers`): while the ANE projects
one chunk's next input, the GPU runs the other's mixer and experts. The second
chunk finds the state and K/V that the first left at that layer. The first
layer's projection runs on the GPU, as nothing could run beside it.

Two chunks leave the ANE idle half of the time. A longer command, of at most
8,192 rows, holds three or four and gives the ANE the mixers' output projections
too (`QwenTarget::addStaggeredLayers`). A layer then runs in two parts, up to its
output projection and from there to the next mixer's input, and each chunk's
first part is followed by the second part of the chunk before it, so that every
projection has a long part to end in. On an M3 Ultra the ANE then works 70 to 78%
of the time and the GPU over 97%. Several prompts of a command may cross from
chunk to chunk, as each boundary has a cell for their states
(`PrefillArena::groupCell`).

- The ANE computes in fp16 and takes values under 2^-14 for zero. Each layer's
  weights are therefore scaled by the largest power of two that keeps every sum
  in range, and rows by their largest magnitude; the join undoes both.
- A row's result depends neither on its place nor on its neighbours.
- The chunks share the prefill scratch except for the few tensors that live
  across a turn (`ownsRows` in `Qwen4Steps.cpp`), and such a command has no lead.
- Beside decoding lanes a command holds one chunk at most, so that the
  [gap](#units-and-passes) stays what it is; its halves take turns where it
  reaches the split's least rows.
- Targets whose experts stream, whose layers wait for the SSD, stay on the GPU, as
  do Inkling 2 and Flint, whose mixers start with other work, and Mistral 5
  (`QwenHybridLayout::overlapsMixers`). So do an adapter's projections and the
  outputs of a target of more than 64 layers: each hand-over ends a command
  buffer, and the queue holds 512.

macOS turns the ANE off after about 5 s without work, a reply being written
included, and after about 10 s it maps a program's functions again at their first
use. On an M3 Ultra a prompt after a pause then took 250 ms longer
(Qwen3.6-35B-A3B), more than the split saves of 3,300 tokens. Two rules keep that
from it. Each function size is a program of its own, as a function takes the
longer to map, the more its program has. And the loop queues two tiny jobs a
second before it waits (`ane::Awake`), until the idle release; they run on the
loop's thread as the split's do, since calls that overlap make macOS cancel a job.

The start chooses the least rows of a split command and of one with the outputs,
which cost a short command more in its experts' tiles than they save
(`engine::finishAneMixers`). It times whole commands of five layers on the GPU
alone and in both forms, at 4,096 rows there and back, so that a Mac that slows
down favors none, then down by halves while the split gains 5%. It compares the
outputs with what the inputs alone save in all layers, as the first layer's stay on
the GPU: one of the five timed, but of 40 when they serve. Where the outputs
lose at 4,096, it times 8,192 with them against two such commands. The result is
remembered as below.

Where the outputs gain nothing, the ANE has no time left, and whole inputs may
already keep the GPU waiting. The start then looks for the share of each input
projection's columns at which neither waits (`quickestShare`); the GPU computes
the rest. A command takes the longer of two lines: the GPU's own work, which
shrinks with the share and which half of the columns shows, and the ANE's, which
grows. The start times where they should meet and draws the second line again
until a share is no quicker, four at most past the half. It takes the middle of
five timings of each, which near the best share vary by up to 2.5%, and builds
for them only the layers and the chunk they run. A share takes the place of whole
inputs only where it is quicker by more than the timings vary. The outputs'
surfaces go back first. The columns the ANE leaves begin at a tile, in any segment.

The split takes its surfaces and the further chunks' scratch
whole or not at all: it runs where the plan still holds the context asked for and
as many requests at once.

Against the products in fp64 the ANE errs as much as the GPU's bf16 outputs do,
0.17%. It moves the next token's distribution as far as a prompt cut at other
rows moves it on the GPU alone: a KL of 7e-3 to 1.6e-2 against 6e-3 to 1.4e-2 on
Qwen4-35B-A3B and Qwen3.8-Flash-Next.

### Set-up

`runtime/engine/AneSplitStartup.cpp` sets the split up in two parts. Before the KV
pool is allocated, it decides whether a split may run and reserves its memory.
As the last step of the warm-up it finds the share, builds the program and
checks it.

The split's memory comes out of the KV cache's. With `--max-context` the split
gets at most the channels that still leave that context. Without one it leaves
at least half of the context that the GPU alone would have. The plan always
reserves the largest split that may run, whatever is chosen later, so that every
start of a model on a Mac serves the same automatic context. A relaunched engine
keeps the first engine's context and takes a split within it, unless the Mac's
budget shrank so that the plan holds less; then it serves that.

The share comes from a calibration (`AneFfnCalibration.cpp`). It times a few
layers at two shares and fits a layer's time as the longer of the ANE's part and
the GPU's, where the GPU's part also pays for the bandwidth the ANE takes. A
split must gain 5% on the GPU alone, and its least chunk is the one from which
no larger chunk loses more than 2%. As the timings of a Mac move while the ANE's
programs compile, each split layer is timed right after the same layer on the
GPU alone.

The result is remembered for the Mac, the model, the build of macOS and of the
engine, `--activations` and the units that the plan holds. Timing every start
would cost seconds, and a stray timing would compile a new program. Three rules
keep a bad calibration from staying:

- "No split gains" is never remembered, as another client of the ANE can cause
  it.
- A record carries what it rests on: what a full chunk's FFN took the GPU alone,
  what the prefill took beside it (the mixer), and what the check below took the
  ANE. If one is more than a tenth longer than this start's, the Mac was busy
  then, and the start calibrates again. None of them tells alone: load on the
  FFN's timing shortens the mixer. An M6 that is warm takes a tenth longer than
  a cool one, for the prefill and the FFN alike, so the FFN may be longer by as
  much as the prefill was. A start on a busier Mac keeps the record. All this
  adds one command of four FFN layers to a start.
- `--recalibrate-ane` ignores the record.

Before it serves, every function is checked against the GPU alone over two
layers (`AneFfn::verify`). The ANE's output starts as NaN, so that rows it
leaves out show, and the error may be at most 10% of what the ANE adds. Int8
leaves less than 3%.

Some Neural Engines refuse a function wider than 16,384 channels. A split
refused above that is cut to it and tried again. When the ANE refuses a model's
split in two starts in a row, later starts leave the GPU alone, and the plan
holds no split, until something in the key changes or `--recalibrate-ane` is
given.

The first start compiles the program, which takes 9 to 30 s; later ones load it
from the ANE service's cache in about 0.1 s. The service holds up to 0.7 GB for
a program outside Metal, which only the host's free memory shows. All work of
the private client runs on one queue at user-initiated priority. At the default
priority, evaluations behind another client's took 234 ms instead of 12.

### Failures and pauses

The split has two ways out while serving:

- It stops for the life of the process when an evaluation fails or takes longer
  than 2 s, or when the join reads a value that is not finite: the ANE computes
  in fp16, whose range a layer can exceed. The CPU then releases the GPU's
  waits, and the same chunk runs again on the GPU alone.
- It pauses for 5 minutes when a command's evaluations took as long as the GPU
  alone would have (`ane_ffn::Breaker`), because another program uses the ANE.
  The results are kept. After the pause one command probes: if it wins the split
  resumes, and if it loses the split stops. The calibration stays, as a new one
  beside the same program would be worse.

A paused or stopped split gives the same answers as `--disable-ane`. The log
names each case, and also commands whose buffers were late because the GPU was
busy with another program's work. The idle release unloads the program, and the
next request loads it again; one that does not load within 10 s stops the split.

### Rounding of the split

The ANE's int8 activations move the next token's distribution. On Qwen3.8-27B
the KL from the GPU alone in bf16 is about 3e-4 at a share of 0.21, and 4e-3 on
an M6, which gives the ANE up to 0.97. The likeliest token stayed the same
wherever it led the next by 0.1 or more. The int8 activations of the GPU's own
tiles move it by a similar amount. `backend-benchmark --ane-ffn-share` runs a
given share.

### Tests of the split

`ane-ffn-calibration`, `ane-ffn-breaker` and `ane-split-startup` play timings,
failures and starts without an ANE. `ane-ffn` compares the split with the GPU
alone and injects each fault of an evaluation, `ane-mixers` does so for the
mixers', and `overlap` runs whole commands of two to four chunks; `handoff` and
`ane-program-faults` do the same for the event handoff and the private client.
The ANE cannot share Metal's shared events under the validation layer, so the
parts of `ane-ffn` that evaluate run without it.

## Host steps

A command can run CPU work between its GPU work. A host step
(`metal::EventStep`, `CommandGraph::host`) runs on one thread of the backend
after all GPU work before it, and the work after it starts once it returns. It
reads what the GPU wrote and writes shared buffers that the GPU reads next:
loading experts, staging table rows, resolving spilled K/V. These rules hold:

- A step must not call the backend, and it owns what it touches, as it may still
  run after its command was given up.
- A step that throws fails its command. Steps after a failed buffer are skipped.
- `then` is work that the GPU need not wait for, such as starting reads. It must
  not throw, since the command may already have completed.
- GPU work may run beside a step (`EventStep::beside`), such as the experts
  already in memory beside the load of the others. It must write nothing that
  the step reads, and must not use a cache line (128 bytes) that the step
  writes. The backend checks this at submission.

No Metal wait spans a host step, so a step may take longer than the 5 s after
which Metal fails a buffer whose wait is unmet. Only the command watchdog bounds
it, at 120 s without progress. Where macOS never returns a read, the failure
names the oldest read that is out (`runtime/ReadsInFlight.hpp`).

The wait for the Neural Engine is such a Metal wait, and Metal counts its 5 s
from when the queue reaches it. So the GPU work before it must be short. That is one
reason why a prompt's images are encoded in [commands of their own](#units-and-passes),
which complete before the prompt's is submitted.

A buffer that waits for the CPU starts 100 to 170 us after it could. For short
steps one GPU thread therefore spins until the CPU has finished, which keeps the
GPU awake at full clocks. The spin sees the CPU's write only through a memory
scope that Metal's public headers leave out
(`runtime/metal/kernels/host_step.metal`). It is therefore built into a library
of its own, `host-step.metallib`, and checked before its first use. Without it,
steps run with a warning and more delay. Committing the next buffer ahead,
behind an event that the CPU signals, saves almost nothing, because it pays the
same delay.

## Residency and KV extents

Metal must make memory resident before the GPU uses it. All buffers of the
backend lie in one residency set (`metal/Residency.hpp`), which keeps them wired
until the idle release and wires them again for the next command. That set is
never attached to a queue or a command buffer: Metal makes an attached set
resident before every command buffer, so each would wait for all of its memory.
Near the GPU's working set limit this made a streamed decode cycle up to 5.8
times longer. A command makes resident only what it uses:

- Buffers that a dispatch binds are resident for it.
- KV pages are reached through page tables, which hold GPU addresses. As a table
  is written it names the extents its entries reach
  (`PageStorage::writeEntries`), and an encoder that binds the table makes those
  resident. An extent that only the cache holds costs commands nothing.
- A dispatch can list buffers in an address table (`CommandGraph::addresses`).
  The backend writes their addresses as it encodes, so a buffer that was
  released and restored in between is found where it is now. Routed experts and
  the buffers of a batch's lanes are reached this way (`ops::laneTable`).

`make architecture-check` keeps GPU addresses out of all code but the backend
and the page storage.

### KV extents

KV pages of 32 tokens live in extents, Metal buffers of about 128 MiB, all of
one size in a pool. The size is the one that leaves the fewest of the budget's
pages unused (`Layout::extentPagesFor`). A larger budget can so get a size that
wastes more beside an image, but must never hold fewer tokens there than a
smaller one (`EngineMemoryPlan::residentTokensBeside`). An extent is allocated
when a page of it is needed. It stays allocated when its last page is free,
until a reclaim releases it between commands. The first extents, the runway, are
allocated at the start, and warm-up runs on them: 64 pages for up to four lanes,
and in proportion for more (`ExecutionLimits::runwayPages`).

An extent has a form for its life. A Full extent holds a region for each layer
and, for a block-sparse target, the plane of its index. An Index extent holds
only that plane, for pages whose K/V is on the SSD; on Qwen3.8-Flash-Next it is
17 times smaller. A page changes form by moving to an extent of the other form
(`KvPool::movePages`), and its references follow it.

A reclaim releases extents, not pages. It first gathers the free pages: when
those of a form cover the extent with the fewest pages in use, the pool copies
these out and releases it (`KvPool::compactExtent`). A page that a disk transfer
reads or writes stays where it is and pins its extent. The host's pass short of
critical pressure, a pool's growth and optional work leave one empty extent for the
next request, and a pool that spills always keeps an extent's worth of free Index
pages, because a page can only spill into one, also at the memory limit.

`/status` reports extents under `kv`. `allocated_bytes` is the high-water mark
of whole extents, not the bytes of the tokens held; the held pages times
`memory_plan.model.kv_page_bytes` give those.

## Admission and eviction

All memory of the engine is asked for on the engine's thread. `MemoryGovernor`
admits every allocation: it holds the engine's limit (`--max-memory`) and judges
what the Mac has left. A refused request asks `MemoryLedger`, which holds the
one rule for who gives memory up and in which order. The cache, the pools and
the lanes only offer what they could give (`VictimSource`). So a new consumer of
memory becomes an account or a pool of the ledger, never a rule of its own.

### Memory claims

Every allocation is made for a claim, whose class says why:

| Class | What it is for |
| --- | --- |
| `Floor` | What serving needs at all: the start's allocations, and the restore of the weights while requests wait |
| `InService` | A running request: its KV growth, the blocks it reads back, its replay point |
| `Start` | A request that wants a lane beside others |
| `Optional` | What the work can go without: checkpoints, KV beyond a prefill command's first boundary |
| `Growth` | A pool growing back toward its cap |
| `Host` | The control pass, on behalf of the rest of the Mac |

A claim either can wait for memory that transfers will return or needs it at
once. Claims are ranked by priority; then a request that has waited for memory
comes before every later one; then decode before prefill, more finished work
before less, and the earlier request (`ClaimRank`). Lanes yield in the reverse
order. So no request waits behind one sent after it, and two that each need most
of the memory do not take it from each other at every try.

A claim that waits holds what it lacks against all claims ranked below it, so
that memory which lands goes to the first in line. There is one exception: the
KV growth of a decoding lane goes ahead of prefills and starts of its priority,
because its stream stalls while it waits.

The host's rule weighs a claim against the Mac's spare memory, beyond a reserve
of 7% (2 to 7 GiB):

- An allocation that can be put off needs normal memory pressure and leaves 1
  GiB free. A pool's growth also leaves what the running lanes are projected to
  need.
- A request in service may go past both when nothing else meets its need, short
  of critical pressure, since waiting would stall work.
- A `Floor` claim also passes, as long as macOS could make room by swapping.
  That fails beside another GPU program, whose memory is wired.
- Critical pressure refuses everything, except an allocation no larger than what
  the same work has just given back (`MemoryGovernor::Scope`).

macOS shows released Metal memory up to 0.4 s late. What was given back counts
as returned until the counters show it, so nothing is paid for twice.

### Memory rules

Every claim that lacks memory walks one order (`MemoryLedger::Order`), cheapest
loss first. It skips what its rights do not cover:

1. Idle state buffers beyond those of the next lane. After 10 s without a
   request these go back by themselves.
2. Expert chunks that were only lent to the store, then cached units that free
   memory at once.
3. Caches that the model rebuilds when it needs them, such as image rows and the
   vision scratch.
4. Cached units that must first be written to the SSD cache.
5. The command between its passes, then pages of spilling lanes that have a
   copy, then the claimant's own conversion to spilling.
6. Chunks of the expert store and of the hot block cache above their floors, and
   the memory of the mixers' Neural Engine split (`AneSplitPool`).
7. What another request uses.
8. The state buffers kept for the next lane.

`takeRights` derives a claim's rights from its class, its timing and the
pressure, and is the only place that does. In short: a running request that can
wait may go through the whole order; a start takes caches and, of step 5, copied
pages of lanes of its priority or below; growth takes only cache that frees at
once; optional work never waits for a write; and no claim of a request takes
from a lane of a higher priority.

The ledger first adds up the most that the order could give, and takes nothing
if that does not cover the need, as a partial take would cost without helping.
If it does, units go one at a time until the need is met. Once a unit has to
wait for a transfer, nothing past step 4 is taken. A lone lane whose refusal
would end it takes what there is regardless. When no lane of a command can grow,
the lowest in rank is suspended. A lane alone fails with `capacity_exhausted`
when nothing is left that could return memory.

A need can be for pages of a form or for state buffers instead of bytes. Such a
need is met in place: the units it takes leave their pages in the pool, and no
extent is released that the claim would only allocate again.

#### The cache's order

Within the cache, one order decides (`Cache::phaseAfter`):

1. Checkpoints that no running lane needs, oldest first: they save the least.
2. KV that no state restores through: it saves no prefill.
3. History that can leave without a write. A state is history once a later
   request went on from a deeper one, unless another conversation parts from the
   chain below it.
4. With [sliding windows](#sliding-windows), the window units that only states
   hold.
5. Window units of points on the SSD, which first need a write.
6. Everything else by last use: first what keeps a copy on the SSD, then the
   running lanes' own recovery points, then what would be lost.
7. What requests in service use. Only their own claims and critical pressure
   reach this.

Two things are kept from some claims because they are sure to be used again: the
newest state, from which the next turn resumes, and the chains that queued
requests will restore. A pool's growth and the host's ordinary pass leave both
alone. Once the weights are released for idleness, the host's pass takes the
whole cache, as the next turn waits longer for the weights than for a restore
from the SSD.

The count and the take read the same walk, so a count never promises more than
the take gives. Tests assert this (`Cache::checkAnswers`), and `/status` counts
the misses in production (`memory_governor.count_checks`).

#### The host's passes

Between commands the control pass looks at the Mac
(`MemoryGovernor::controlPass`). If the 1 GiB margin is short, it reclaims up to
the shortfall by the same order, once a second at most, as the counters need
that long to settle. macOS's warning alone takes nothing; it holds back starts
and growth. Under critical pressure the pass goes through the whole order but
waits for no write: K/V that states still need stays where an SSD cache takes
writes and has no copy of it yet.

#### Starts

A start is priced at its prompt plus up to 4,096 tokens of output. Beside other
lanes it must find its KV, its state buffers and the projected growth of all
lanes in what a `Start` claim may take, else it waits. A start that will spill
also commits room in the SSD cache for its KV. When the first start is refused,
the starts behind it are not tried, so that freed memory reaches the first;
`admission.held_behind_refusal` counts them. A refusal by the SSD cache's quota
holds back only those that need some of it.

When only the Mac refuses a new state buffer, a start may pay for it at once
(`Engine::startExchange`). What it can release immediately must cover the
buffer, the Mac's whole shortfall and the growth of all lanes; otherwise it
takes nothing, and only starts the writes that would make it possible later.
Dropping unwritten cache instead cost conversations between two turns their
newest KV.

A prompt alone that hits the limit goes on in smaller commands where its writes
give memory back (its images' rows, or KV that spills); any other fails there.

#### KV that spills

On a target with [KV on the SSD](server.md#kv-on-the-ssd), a request runs
Resident, with its KV in memory, or as Spill, writing each finished page to the
SSD cache. A start runs Resident where its KV fits (`Engine::placement`). A
Resident lane whose growth is refused converts itself to Spill if its copied
pages would then free enough. No other claim converts a lane.

A Spill lane still keeps its pages Full and decodes from memory. Only when a
claim reaches step 5 do its oldest copied pages move to Index form
(`Cache::releasePages`). That is worth it only if whole Full extents come free,
more than the lane's new need for reads (its floor of the hot block cache, or
staging). Pages shared by several lanes move only if all of these are released,
and never while a Resident start restores through them. `--kv-spill always`
moves pages as soon as their copies land.

#### The memory plan

`runtime/engine/StreamedMemoryPlan.cpp` divides the budget before the load. The
routed experts load whole only if the budget also holds the KV of 64K tokens (or
of `--max-context`), all floors and the PLE table's share; otherwise they stream
through what these leave. A larger budget therefore never serves a shorter
context.

A token table (`QwenTargetDimensions::streamsTokenTable`: Mistral 5) streams through
4,096 rows, at a host step a decode cycle, and loads once the experts are whole and the
KV of the model's whole window fits beside it, so that here too a larger budget never
serves a shorter context. A store of four or more expert sizes may hold fewer
slots of a size than a layer has experts: what a long chunk lacks passes through the
staging as guests, slots that only that load names.

The expert store's floor is 85% of its slots, or all of them where the KV can
spill instead, as each chunk it gives up costs SSD reads for the rest of the
run. Meanwhile the store borrows memory that waits for another use: the floors
that only spilling requests need, whose chunks any claim takes back first, and
the vision tower's, until the first image.

A pool grows back one unit at a time, after 30 s in which no request went short:
chunks that came back sooner went to the next claim, and each round costs their
refill. A lent chunk also waits until the Mac has not been short for five
minutes.

The mixers' split is a pool of one unit. Without it the GPU runs the prompt alone, so
it costs less than a request that waits for another's whole prompt: on a 32 GB M1 Pro a
short request beside one of 24,500 tokens waited up to 31 s for 162 MiB while the split
held 450. The programs stay compiled, so it is back in 0.1 s once memory allows.

A group of prompt chunks runs the experts of each two together, which reads a layer's
experts and pads its last tiles once for both. The scratch for it comes out of the room of
states and K/V where that is large (`ModelMemoryPlan::joinExperts`), never at the price
of a request that runs at once.

### Suspension and promotion

A lane that yields keeps its place: suspended requests resume before new work of
their priority or below, one at a time. Each goes on from its latest state: its
prompt's replay point or, once its reply is 2,048 tokens past that, the reply's
newest state. When all lanes are taken, a new request of a higher priority
suspends the lowest-ranked lane.

Strict priority would starve lower priorities, so a request that has waited 10 s
behind higher ones rises one level (`Scheduler::promoteStarved`) until a command
does work for it. A `normal` request beside steady `foreground` work thus
commits prompt rows or a token at least every 10 s plus two commands, and a
`background` one every 20 s plus two, given a lane and memory. A promotion buys
one command, and while a request with a higher priority of its own waits to
prefill, only a chunk. It changes scheduling alone: the ledger and the choice of
who yields go by the original priority.

The log has a line for each decision that waits, falls short or takes something
from step 5 on, and `/status` shows waiting claims and accounts under
`memory_governor`.

## Replay points and checkpoints

KV can be cut at any page, but a recurrent state exists only where it was
captured, and so do the draft's context and the inputs of convolutions. A
request can therefore resume only at a boundary with a cached state. The engine
captures these:

- The replay point: the last whole page before the generation prompt, the text
  that the chat template adds to open the reply. The next turn may render that
  text otherwise.
- The head: the end of the system prompt and tools, for every conversation that
  shares them.
- Checkpoints every 4,096 tokens of a long prefill. Each replaces the last one,
  once it is published, so a command that fails leaves the lane something to
  resume from. The last ones below the replay point and below the head stay
  cached, for prompts that differ just before those.
- Junctions, where a later request parts from a cached chain.
- The reply's states, one at each whole page while it decodes, each replacing
  the last.

A follow-up resumes from the deepest state on the chain that its prompt shares.
A request whose prefix another one is about to compute waits for that one's
state, without a lane or memory. Higher-priority work never waits for a lower
one.

The replay point is in use until its request ends, and so is the KV that it
restores through. Then it becomes the cache's newest state. A prefill command
reserves the buffers of the states it will reach before it runs. If they are
refused, the replay point can take the buffers of the lane's checkpoint once the
command has completed. A checkpoint does without.

### Replies

Only clients that send a reply back token for token can use its states. The
cache therefore treats these as opportunistic: they go first and are never
written to the SSD. When a prompt renders an earlier reply back
(`CacheLookup::rendersReply`), the engine keeps the last state of that
conversation's next reply like a replay point. Each conversation is judged by
its own chain.

A client may send a tool call back in other words than the model wrote it. The
reply's last state before its first call therefore stays as a spare until a
later prompt goes on past it. The first refused claim drops the spares.

A turn that resumes from a reply's state computes on what decode wrote, not on
what a prefill of the same text would give. GDN states differ slightly between
the two: the next token's KL is up to 3e-3 on Qwen3.6-35B-A3B and 1.4e-2 on
Qwen4-35B-A3B. `model-runtime-oracle` holds them to twice the largest that was
measured.

### What a state holds

- The recurrent state of the GDN and delta product layers, as int8 codes with a scale
  for each 32 values of a row (`ops::StateCodec`): 38 MiB on Qwen3.8-27B instead of 144, at
  an error of 0.8 to 0.9%. It is encoded once at capture and decoded once at
  restore. A scale for each column instead would span rows of very different
  size, with 2.4 times the error.
- The convolutions' last input rows, and on the Qwen4 families the PLE history
  and the indexer's pending keys, as the lane holds them.
- The draft's context: 2,048 rows in 4-bit codes, 5.6 MiB on the 27B, from which
  the draft computes its K/V again in the request's first chunk. The K/V itself
  takes 40 MiB.

A state is captured at a row inside a prefill chunk or a decode step. In a
chunk, each layer stops at the row, stores its part and goes on. In decode, the
rows before the page are folded into a cached cell (`ops::GDN::addFold`), and
the state counts only if the lane accepted those rows. Cached states and lanes
use separate pools of buffers, so evicting a state never frees a lane's.

### History

As a conversation grows, its older states become history. Under memory pressure
only some of these are written to the SSD cache: the first of a chain, then one
for every 8,192 tokens (`--cache-history-spacing`). Going back in a conversation
then costs at most about that much prefill, as long as the SSD cache has room
and takes writes.

## Prefill and decode scheduling

One command runs at a time, a prefill or a decode cycle, and `Scheduler::next`
chooses it. The scheduler prices prefill commands by a line fitted to the latest
ones: a fixed part, a part for each row and a part for each query-key pair
(`PrefillCost`).

### Decode cycles

A cycle is one command in two parts. The draft's part goes to the GPU as soon as
it is encoded, and the target's part is encoded while the draft runs, so it must
not write anything that the draft reads. A cycle also leaves the next cycle's
draft layers on the GPU, the tail, which run while the host takes the results
and plans. The next cycle continues the tail only if the same requests decode
from where it assumed; otherwise the command waits for it and drafts anew. The
outputs are the same either way. Without the tail the GPU would stand idle for
about 0.3 ms between two cycles. Where the target's token table streams there is none:
the host stages the draft's rows once it has read the results.

Greedy, sampled and constrained lanes share cycles. For constrained lanes the
server computes token masks while the GPU runs the target, and only the token
selection waits for them. The engine sends a lane's rows as their tree, and the
grammar walks it on copies of its matcher, never backwards: LLGuidance before
1.10.0 can give a wrong mask after a rollback. A server that does not answer
within 5 s fails that request with `mask_timeout`.

While a prefill waits, a cycle takes only as many rows as fit into the decode
gap G (`--decode-gap`, 500 ms) at the measured costs. Cycles without a measured
cost take no such bound.

### The rows of a step

The draft proposes a block of eight rows for each lane, or of sixteen for a Muse
Glimmer lane alone in its step on Apple10 and Apple11. Its selector grows each
lane's candidates into a tree (`draft_select_tree`), best first by the estimate
that the target accepts a row's path. The estimates come from a model of the
draft's probability and the row's depth (`VerifyBudget`), one for greedy lanes
and one for sampled ones, which the engine refits to what the target accepted.

The host adds what it knows without the draft: the tokens that a grammar forces
next, or those that followed the latest earlier occurrence of the lane's last
tokens (`LookupIndex`). Where such copies fill the rows at a chance of 0.9 or
more, the cycle runs no draft.

Under `--verify-rows auto` the host chooses the number of rows before the cycle
runs:

- Normally `StepCosts` takes the step with the most expected accepted tokens for
  its cost. A start measures the cost of each class of steps that run the same
  kernels, and later starts take it back. Serving only adds what a long history
  costs.
- Where experts stream, a row's cost depends on what the store holds, which no
  start can measure. `CostLine` fits the time of the cycles served to their rows
  instead, and the GPU verifies the rows whose chance is worth their time.

`--verify-rows all` takes up to eight rows a lane in every step, whatever was
served before.

A sampled lane's token is a function of the seed, its position and the tokens
before it (`metal/abi/Sampling.h`). So no draft changes what is drawn, and the
draft may read the same noise to propose the very token that will be drawn.

A Qwen draft proposes from a part of the vocabulary while the lane's last 64
tokens lie in it (`DFlashDraft::proposesFrom`), which spares its pass over the
head 40 to 61% of the rows. The target verifies over the whole vocabulary.

### Which prompt leads

Within the most urgent priority the prompt with the fewest rows left leads. To
keep long prompts from waiting forever, a request that later arrivals have
overtaken for long enough becomes overdue and leads, the oldest first. "Long
enough" is the larger of two times, for each of up to seven other lanes: a unit
of G with the decode it owes, or the rest of the request's own prefill, and at
most two minutes. The time of turns counts, with their decode cycles and image
units, not their number.

Overdue long prompts may take at most 35% of prefill time from prompts that
would lead otherwise (`SchedulerConfig::longPromptShare`). With one lane,
prompts start in order of arrival.

Admission starts a prompt only if the next command serves it, and the prompt is
overdue, leads the command, ends in it, or joins only prompts that end in it. A
lane that waits for its turn would hold memory for nothing.

### Units and passes

While others decode, a prompt runs in units that each take at most G:

- Usually a unit is a command of as many rows as fit into G, but at least 512,
  or the least that the Neural Engine split takes. Each command has a fixed
  cost, so smaller units would slow the prompt more than they help the streams.
- Where a command must read much from the SSD whatever its rows, as with
  streamed experts or a spilled history, up to four chunks run as a group, which
  reads everything once. The group runs in passes over the layers, each about G
  long at most and of no more layers than have command buffers for their experts'
  loads, and decode cycles run between them. Only the last pass commits rows.
  Where rows of a streamed PLE table are still on the SSD, the first passes
  leave room for their reads.

The images whose rows a unit would read are encoded before it, in image units
(`BatchPlan::images`, `Model::encodeImages`) of as many of a tower's blocks as fit in G.
A unit consumes no rows and owes the decoding lanes their share as any other. The
prefill is planned anew after each, first without the lanes that await images: a prompt
that ends in one command or has fewer rows left runs then, also one that arrives meanwhile,
unless its priority is lower. One such command runs between two units. Where it takes longer
than the units before it, further units make that up first, so that prompts delay an image
by its own time and one command at most. A longer prompt waits, as it does for the image
prompt's rows. A prompt whose image is encoded in part leads its priority until the image
ends, and others with images start after it, as another image would take its place in the
encoder's scratch and it would begin anew. The blocks give the same bits in one unit or in
several.

A lone prompt whose PLE rows are on the SSD may also lead with its first rows:
they run the next layers alone while the others' rows are read (`PrefillLead`).
As this follows the SSD's time, `--verify-rows all` allows no lead.

A command between its passes is given up if a prompt of a higher priority is
ready, or if one of its lanes must yield. Its work is lost and runs again later.
Prompts of the same priority wait for its end.

Other prompts join a command that has room for them if that spares them a
command of their own. A lane that reads spilled history limits who can join. A
command cuts a prompt only at whole tiles of 8 rows, so that a prompt's rows
share their attention lists with the same rows whatever runs beside it. The
halves of the Neural Engine split are the exception.

### Decode's share

A prefill unit owes the decoding lanes `--decode-share` (0.5) times its own time
before the next unit runs. So under a backlog of both, decode takes about a
third of the time, and more where a cycle is longer than what it is owed. The
share moves latency between streams and first tokens; it caps no throughput. A
stream then waits at most about G and one cycle between two tokens beside a
prompt. `metrics.decode_gap_causes` counts the longer waits by cause.

If a decoding lane was left out of a cycle because its memory is still landing,
the next unit waits for it, at most as long as the last unit took.

### GPU share

`--gpu-share` and `POST /v1/gpu-share` make a loud Mac quieter. At a share of P
percent, each command owes a pause of its duration times (100 / P - 1), and the
engine pays once 50 ms are owed. A pause after every command would fall short of
the share, since each ends about 2 ms late and the GPU starts slower after it. A
command's time runs from its plan to its end, and neither pauses nor the idle
time before a command enter the cost samples. An idle engine pays its debt and
earns no credit. A new share starts from nothing owed.

The GPU's power follows the share, and the tokens stay the same. Shares below 50
are refused: they buy little, as commands run slower after long pauses, and 50
already halves the power.

### Resource waits

A request that waits for memory or for the SSD cache's quota fails with
`resource_timeout` after 30 s without progress. The limit starts again whenever
a lane works that was submitted before it, or that was admitted before the
refusal and holds what it needs, because such a lane may still give it back
(`Engine::tick`). The request's own deadline applies throughout.
`admission.stalled_wait_ms` shows how far into its limit the furthest request
is.

A request that cannot fit even alone, with the cache gone and the expert store
at its floor, fails with `capacity_exhausted`, which names what it lacked. The
`Error` frame carries the prompt length that would fit, and from that the server
answers `context_length_exceeded`. A retry would fail the same way.

## Sliding windows

Some targets (Inkling-2-Mini, Flint, Muse Glimmer) mix layers that attend to the
whole history with layers that read only a window of recent keys. All layers are
paged, but a windowed layer's K/V is needed for the window alone, so a cached
block of 32 tokens has two units:

- Its base unit is one page, with a slot for each layer that no window bounds.
- Its window unit is a few pages of the same size, which hold the windowed
  layers (`Layout::windowUnitPages`; five on Inkling-2-Mini). One page size
  means that a page freed by a window unit can serve as a base unit.

Only the pool and the page tables see pages; the cache and the SSD see blocks
and units. A lane has one page table for its base pages and one for each page of
a window unit (`ModelBatchItem::windowTables`). A layer binds the table of the
page that holds it, so the kernels know nothing of this.

The two units live apart:

- A lane holds the window units of the blocks that its window reads, and lets
  each go as the window passes it. The memory plan prices a request so
  (`kvWindowFloorBlocks`). Admission does too, but only without a writable SSD
  cache: writes in flight can hold units beyond the window.
- A cached state needs the window units of its tail, the last blocks its window
  reads, as a request that resumes there reads them whole. A cached block holds
  its unit only while the tail of a cached state needs it. The state is
  published only if every block of its tail has its unit.
- A unit that nobody holds is free at once.

So a cached block costs its base page alone, 528 KiB on Inkling-2-Mini, and 3.09
MiB inside a tail. Every claim can release states for the units of their tails,
superseded ones first ([the cache's order](#the-caches-order)): a lane's price
counts no tails, so a lane at the limit reaches its planned length only by them.

A block that another command computes again takes that writer's page
(`kv.window.upgrades`), not the reverse, because the writer's next rows read the
page beside its own command's rows, whose last bits can differ.

On the SSD a block's copy has a base part and a window part, each in a file of
its own. A copy holds what its block held, and gains a window part if the block
gains its unit later. A full quota gives up window parts first once no state
needs them. A state can be taken back after a restart only if its whole tail has
window parts of the same copies.

## Disk tier

The [SSD cache](server.md#ssd-cache) holds copies of cached states and KV pages.
RAM and disk copies share one tree of blocks and one order of use. A restored
prefix keeps its copy, so that its next eviction needs no write. KV pages are
written straight from their extents. A state is first copied into one staging
buffer, which frees its memory at once. The memory plan sets this buffer aside,
and it goes back while the tier takes no writes.

The disk plays no part in a dense target's plan, so the tier never changes its
context. A block-sparse target's KV may live there, so its first start counts
the volume's room. Where the plan cannot hold the staging buffer, or no volume
has room, the tier is off, and the start goes on.

### Room and writes

`DiskSpace` measures the volume at each control pass, on the SSD readers'
threads, as a network share can take seconds to answer. Automatic sizing allows
the tier a quarter of what the volume has beyond its floor, its own files
included, up to 32 GiB; a given size is taken as given, while the volume keeps
the floor. KV of running requests may use all of the room above the floor. A
limit that shrinks is met at the next pass by giving copies up. A persistent
tier's limit covers its own cache and those in its directory that no process holds;
the latter go first. When a write finds the volume full although it seems to have
room, for a second time, the tier keeps to what it holds from then on.

`--max-cache-disk-writes` is a budget for each day, a bucket that refills over
time. One gate reads it before the engine starts a write (`DiskBudget::admits`),
so a write that was started is never refused. Once spent, the gate stays closed
until an eighth has refilled, which gives a few useful spells instead of single
writes. Meanwhile the cache behaves as if the disk took no writes, except for
the KV of requests that spill, which their admission paid for.

At most 64 KV writes are in flight, of which copies ahead of need may take a
quarter and spilling requests half, so that a reclaim always gets its own. While
a command waits for SSD reads, writes yield to them for up to 2 ms a MiB.

### Copies ahead of need

A reclaim is quick only if what it takes is already copied. `WriteBehind`
therefore copies restore points of at least 2,048 tokens ahead, one at a time:
the KV of the chain from the root, then the state.

- A temporary tier, which only serves reclaims, copies a point 10 s after it was
  published, and only if within the last minute a claim reached cache that could
  not go without a write. A Mac with enough memory therefore copies nothing ahead.
- A persistent tier must survive a crash, so it copies whenever a conversation
  has grown by 2,048 tokens past its last copied point, and the head of a prompt
  at once. For this it takes room only from what is worth less than what memory
  holds: useless copies, history, and points that no request has used for six
  hours. Otherwise conversations taking turns at a full quota would rewrite each
  other's chains without end.

Both wait while the tier serves a restore, a reclaim or a spilling request. A
clean stop gives the points that wait up to 6 s.

### What a full quota gives up

A full quota ranks each copy by what losing it costs (`Cache::freeDiskSpace`),
and within a rank gives up the oldest first:

1. Nothing: KV that no state restores through, and window parts no state needs.
2. A write, or a long way back: history, and copies of what memory still holds.
3. A hit: the only copy of a restore point.
4. A request: the only copy of a state in use.

A write takes room only from what is worth less than itself, or it is refused
and its item leaves without a copy. What a queued or running request will
restore is never given up for a copy. A restore marks the whole chain as used,
not only its tip. Without that, the roots of all conversations were the oldest
copies, and one demotion broke one conversation after another.

### Files and slots

There is one file for KV pages, one for states and, with sliding windows, one
for window parts, all under one quota. A slot is its payload in host pages at
its index times that size. A freed slot returns its quota at once, and its
blocks to the volume as a hole as soon as the file's worker gets to it. APFS
fills small gaps before a write past the end of a file, and allocates up to a
write into a hole at the end. `SlotFile` therefore punches the gap again, and
cuts the file off after its last live slot. The blocks of the files then match
the live slots to within what APFS allocates ahead.

Without `--persistent-cache` the files are temporary and unlinked as they are
created, so nothing remains after a crash. With it they stay in the cache's
directory, each beside a file of records, for one engine at a time.

Every slot and record is enciphered with AES-256 in counter mode under a random
nonce of its own: a temporary file under a key that lives in its memory, a
persistent one under a key derived from the server's `thinking.key`. File sizes,
times, the model's namespace and the length of each stored reply stay visible.

All transfers bypass the page cache. States move on their file's worker, which
reads and enciphers them in parts on several cores. KV pages are read by the
engine's SSD readers, several at once. A transfer runs beside commands: no
command writes a cached page or uses a page before its read has landed. A failed
KV write leaves the page in memory. A failed read drops the copy, and the request
resumes from what is left. A write that fails for another reason than a full
volume ends all writes to that file.

A persistent copy carries a CRC-32C inside its enciphered record, checked at its
first reads after a restart. In a file whose pages are read by blocks, each block
has its own. A copy that fails is a miss, or, where a running request reads the
block, `kv_unreadable` for that request.

## Native protocol

The server and the engine exchange binary frames over the engine's stdin and
stdout. `runtime/engine/Protocol.hpp` gives every layout, `server/protocol.py`
mirrors it, and `protocol_golden.txt` pins both, so the two must be of one
version. Undefined flag bits are refused.

### From start to stop

The engine opens its transport before it reads its command line, so that every
failure can be reported. It sends `Warming` after each step of the warm-up
([warmup and pipelines](#warmup-and-pipelines)), then `Ready` with what it
serves: lanes, context, images, the vocabulary and stop tokens, against which
the server checks its tokenizer. A start that fails sends `StartFailed` instead,
with a class of failure by which the server decides whether to start again and
the app chooses its words. An engine that ends without either ends the start
with how it exited.

`Stop` ends a request whose text met a stop condition as completed; `Cancel`
ends it as cancelled. An engine whose input closes stops as on a stop signal.

`runtime/Supervision.hpp` holds every time limit that one process holds another
to, with its reason. The server derives its own from these
(`server/supervision.py`), and the app mirrors one. Change them there alone.

### Thinking budgets

A request may carry a thinking budget: the number of tokens, the tokens that end
thinking, and, for models that open their thinking themselves, the tokens that
open it. The engine counts as it selects tokens. Where the budget runs out, it
sets the selection of that depth and of all deeper rows to the end tokens,
unless the row's path has already ended thinking, so acceptance cuts the draft
there. The rest of the end becomes the lane's next proposals. A lane with no
budget left cannot open thinking again, as the opening token's logit becomes
-inf. For a constrained request the end waits until the grammar admits it.
Requests without a budget cost nothing.

### Scores

A score request names 2 to 255 tokens and gets their fp32 logits after the
prompt, with no sampling, draft or output. It may fill the whole context.

## Failures and crash traces

A result that is not finite fails one request, not the engine. The last row of
each lane's final hidden is checked in every prefill chunk, and every selection
finds a row without a selectable token. The request ends with
`model_result_invalid` before anything of the failing step reaches the cache or
the client; the rest of the batch goes on. If it had restored a cached state,
that state is dropped, so the next request computes it again. The memory of such
a request is cleared where a later holder could read it: attention weighs rows
past a request's end by zero, and zero times NaN is NaN. GPU faults and broken
invariants of the engine stay fatal, and the server starts a new engine.

Request logs leave out bodies. Crash traces need `SPLASH_CRASH_TRACE=1`, since
they can hold private conversations in plain text. An engine that fails after
Ready then leaves its last frames in `~/Library/Logs/Splash/crash/`, at most 512
frames and 16 MiB, and the newest four traces are kept.
`python -m server.crash_trace TRACE`, run from the root of the checkout, replays
one. A frame over 16 MiB, such as a large image, is kept only as a digest, and
its trace cannot be replayed.
