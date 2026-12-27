# Internals

## Code and API boundaries

- `server/`: OpenAI Chat/Completions/Responses, Anthropic Messages/count_tokens,
  typed judgments, templates, streaming and input processing. No client-version
  branches.
- `runtime/engine/`: scheduling, memory admission and reusable request state.
- `runtime/model/`: target/draft execution and vision.
- `runtime/ops/` and `runtime/metal/`: operators and Metal kernels.
- `runtime/ane/`: the Neural Engine client, on the private AppleNeuralEngine
  framework, and the handoff of a Metal command's work to it.
- `install/`: launcher, client configuration and model installation.
- `dev/`: maintained tests, benchmarks and build/release tools.

Within `server/`, `server.py` owns HTTP and startup: one route table that
names each endpoint's handler and error shape, admission, body reading, and
the collection of each generation and the guard of its stream. Each API has
one module in `dialects/` that holds its whole contract: its routes'
handlers, how its requests convert to Chat, its complete and streamed
answers, its error shape and its state (`openai.py` for Chat and text
completions, `anthropic.py` for Messages, `responses.py` for Responses and
the responses it stores, `scoring.py` for /v1/judgments and /v1/systemone
and their finite-choice prompts). `request_fields.py` reads the fields every
API reads alike, `chat_messages.py` normalizes the Chat messages every API's
request reaches, and `frontend.py` prepares a Chat body or a text completion
as a job. `tokenization.py` encodes the prompts, and `replies.py` keeps the
tokens of generated replies, which it puts back where a prompt holds the reply.
`connections.py` holds the HTTP ingress bounds and `errors.py` the
error shape of OpenAI's APIs, which also answers on paths of no API;
`backend.py` owns native request lifecycles. `output.py` parses
generated text as it arrives, one parser serving streamed and complete
responses alike, in the family's chat format (`chat_format.py`), and
`constraints.py` compiles token constraints. Messages and
Responses build streamed and complete responses from the same block sequence.
Streamed and complete answers differ where a streamed call cannot be taken
back ([Tool calls](api.md#tool-calls)): a call cut by the token limit or a
stop sequence ends with the arguments it sent, which every complete response
leaves out, and a call whose JSON arguments, which the model writes (Inkling),
do not read as an object at its close ends as sent, which a complete response
returns as the model's text. `make architecture-check` prevents lower
layers from importing the HTTP entry module and a dialect from importing
another, and keeps one import style in
`server/` and `install/`: a module imports its package's modules relatively.
The server runs as `python -m server.server`; `install/launcher.py` and
`install/models.py`, which run as scripts, import their siblings through a
PEP 366 header. `serve_options.py` defines the options
`splash serve` shares with the server once, each with its check, default,
help and help group, and how the launcher passes it on; it imports only the
standard library, since the launcher parses them before `.venv` exists.

The hyper-connection norm kernels of each compiled width
(`HYPER_CONNECTION_NORM_WIDTHS`, the Qwen4 families' hidden sizes) that run a
mix of up to 64 rows, a threadgroup per stream of one row and of two, must write
the same bits, and so must each combining kernel and the combine and norm it
stands for, and a down projection's low-step epilogue and the low step apart
(a mix of more rows runs a threadgroup a row, which scales the normalized rows
and the injection dots last: its values differ by rounding), which only an
uninstrumented run of the production metallib on the release GPU and toolchain shows
(`build/engine-tests/qwen4-kernels build/splash.metallib bitwise`, which
`make test-engine-metal` runs). Shader validation is a separate bounds and
numerical-closeness gate; it does not establish bitwise equality of
production code. Before release,
compare full-model greedy outputs at the same prompts, cached prefixes and
batch schedule against the base. Repeat seeded sampled requests within each
build, and explicitly check base-versus-candidate seeded output when preserving
a drafting policy. Run with `--verify-rows all` for these comparisons: the
measured costs, and the cost of history and the acceptance learned while
serving, which a cycle's rows otherwise follow, make
greedy and seeded outputs vary from run to run ([Drafts](models.md#drafts)). These are measured
gates, not a guarantee across arbitrary compiler versions or GPUs.

The values the native runtime holds constant (the Metal command timeout, the
KV tier's transfers, the input queue's bound, the latency window, the
write-behind budget, the prefill checkpoint interval and the resource wait),
its clocks and its live host-memory estimate are parameters of the component
that holds them: production leaves them at their defaults and tests set them.
`make architecture-check` keeps production from measuring durations on the
standard library's steady clock or its timed waits, which count sleep: the
runtime measures them on `AwakeClock` (`runtime/AwakeClock.hpp`), and
wall-clock instants on `system_clock`.

## Installation

`install/upstream.py` installs a model from its upstream repository: it
inspects the target, pairs the draft trained for it and decides when to follow
the Hub. The result is an assembly, a local directory of links to the sources'
Hub snapshots, published atomically. The other installer modules each own one
part: `hub.py` the sources, the Hub cache and its pins; `assembly.py` the
assembly layout, its build, verification and garbage collection, and the
metadata derived from a GGUF; `families.py` each family's draft repository;
`local.py` the assembly of local files ([Local model files](models.md#local-model-files)),
which inspects them and publishes them as `upstream.py` does a repository's;
and `models.py` model IDs, selections, the
installation lock, the command line (`install/models.py --model ID
prepare|verify|link|remove`, where `link` prints the selection link) and
running the engine's checks. Since the installer checks a model with the engine, a source
checkout builds the engine before it installs, as `make install` and the first
`./splash serve` do, and a packaged install ships it. The assembly's
`model.json` records the resolved sources and selected formats. The native
loader reads it, and the server holds it while it runs, as `test-http-real`
does across the servers it starts, so a
concurrent installation cannot collect the assembly they serve. It is local
installation metadata, not a file model publishers supply. It records each
file's path, size, modification time and digest: a Hub cache file's is the
blob's name, any other file's its SHA-256, which an assembly that replaces
another keeps for each file it still links unchanged in path, size and
modification time, so only a new or changed file is read for it, before the
installation lock is taken. A file's change time is not recorded: it also
moves when only the file's attributes change (an extended attribute, a
permission, another link). An earlier release's record, which holds it, is
read without it, so the same files keep the assembly that release built, and
its directory.

Installation resolves each source's revision to a commit once, downloads by
that commit and records it in `model.json`, so a repository update cannot mix
files from different revisions. It pins those snapshots in the Hub cache
(`refs/splash/<installation>/<commit>`), so pruning the cache cannot remove files
an installed model links, and once its selection link is published, records
whose the pins are, that link and the UUID of its volume, in
`~/Library/Application Support/Splash/pin-owners`, for every models root of the
account; a link not there yet has no record as it pins, not even one the link
left when it was removed. Publishing a new assembly retires the installation's
other pins, in the repositories it links and in those its predecessor linked;
a predecessor a server holds, whose files the server opens again to relaunch
its engine, keeps its snapshots pinned in its own name
(`refs/splash/<assembly>/<commit>`), which another models root's installations
and pruning the cache respect. The assembly replaced goes, at this publish or,
if a server holds it, at the next publish or `remove` once the server stops,
with those pins and the files of its Hub snapshots no remaining assembly links,
as for `remove`, except that, whichever of these takes it, it leaves whole a
snapshot another tool has downloaded into, one holding a file no assembly links
beyond the JSON metadata the installer reads.

The data directory can be renamed, mounted elsewhere or named by another
spelling, though after a rename in letter case alone, or a move that leaves a
symbolic link at the old path, no update or `remove` frees the files of the
commit installed then. A selection link names its assembly by a path from its own folder,
and garbage collection tells an assembly and a metadata entry by their names,
the digests of what they hold, not by their paths. An MLX model is installed
under the new name as it was. A GGUF model's assembly links its metadata by
path: its next start, also one with a LoRA adapter or a local draft, assembles
it anew with the metadata entry it finds in the new place, without a download,
under another record and so another namespace of the persistent cache. Links by
path, as releases up to 1.9.1 made them, are made again from their folders by
the next start of a Hub model or `remove` in that models root
(`assembly.relink`).
The removals and updates of another models root find one on a disk mounted under
another name in `/Volumes` by the recorded UUID, and keep its pins. A model's pins
by each name its disk had are its own (`hub.pin_owners`): its next start or update
pins by the present name in their stead, and `remove` takes them too. One renamed
on its volume another root knows only once a model starts there: until then its
recorded links count as gone, as a deleted directory's do. So do those of one on
a disk mounted elsewhere than in `/Volumes`, while that disk is away.

A start with a LoRA adapter or a local draft makes an assembly of the installed
one, which a component selection links, `.selections/components-<assembly>`,
named by the assembly it was made of. A publish or `remove` drops each component
selection whose assembly no installation in the models root links any more, as
after an update, so that none keeps an old commit's weights, and with them those
1.9.1 and earlier named by a path. One a server holds stays, with its files,
until a publish or `remove` after the server stops. The next start with the
adapter or draft makes the selection again, without a download.

`remove` takes an installation away under the installation lock, refusing one
a server holds; the model named alone takes every selection of it, Text only's
and a start's own draft's included. Its selection link and pins go, then its
assembly, which garbage collection finds unlinked and unheld, then the entries
its record names in Hub snapshots that no remaining assembly links, the blobs
those named once no snapshot names them, the references to a snapshot that
went, and a repository folder left empty of all but the Hub's own. A snapshot
pinned by an installation of another models root, which this root's records
don't describe, keeps all its files, unless that installation went, as when a
source checkout or a data directory is deleted: its recorded selection link is
gone, and its disk, for one in `/Volumes`, is mounted. Its pins of the snapshot
then go too, as they would keep it from `hf cache prune`. A pin of no record, as
an earlier release wrote, an installation being published writes before its link
or a held assembly has in its own name, one of a disk not mounted and one whose
link cannot be looked at, as in a folder the user has not let the app read
(Documents, Desktop, Downloads), keep their snapshots. To tell, a removal or an
update looks at those links, and in the app macOS may first ask the user to let
it read such a folder. The files an installation of another models root of the
account links stay as well, with or without a pin: a removal or an update reads
the records of the assemblies in the app's models root, `~/Library/Application
Support/Splash/models`, where an earlier release's installations may have left
no record, and in the models root of each link `pin-owners` records, but for a
root that went, for one on a disk of `/Volumes` not mounted, whose files its pins
keep, and for a standalone LoRA's or draft's record, which names its own folder
in a Hub snapshot and no models root. While one of those roots or records cannot
be read, as in a folder the app may not read or where a record is damaged, no Hub
cache file goes, as while a record of this root cannot be read, and a removal
reports 0 bytes, as it does where the files were gone already; the app words both
as "It freed no space: its files weren't found, or other models or tools may use
them." `remove` reports
`{"event": "removed", "bytes": FREED}` on stdout; it fails as `prepare` does
until a link is gone, and a failure to free files after that is a warning.
`prepare --json-progress` reports what it did last as
`{"event": "prepared", "outcome": OUTCOME}`, `updated`, `up_to_date`,
`unreachable` or `kept`.

`hub.Repository.download` first removes the partial files
(`<blob>.<random>.incomplete`) killed downloads left in the repository's blobs
folder, of any blob, each under huggingface_hub's lock on its blob, and
`install/cached.py`, which the desktop app runs as it launches, removes them in
every repository's: the app's Cancel and Quit kill a download, of a model that
may never download again, whose finished files stay for its next download to
go on from. Front ends
such as the desktop app run `install/models.py --model ID prepare
--json-progress`, with which each download also reports its progress as JSON
lines on stdout, `{"event": "download", "repo": REPO, "done": BYTES, "total":
BYTES}`: done first the bytes the cache already holds, then at most four a second
as the bytes received grow (what
the network has brought, a finished file counted whole, or what the Hub cache
holds, whichever is more), and done equal to total once it succeeds. A failed
`prepare`, with or without the flag, ends with
`{"event": "error", "kind": KIND, "message": TEXT}` on stdout, which the app
words by its kind and `splash serve` records as its start's failure. It is an
interface between Splash's front ends and its installer, not a public one.

Over Xet, `hub._fetch` has huggingface_hub fetch one file at a time. Where
hf_xet fails, at its token's request or in a transfer, or crawls
(`hub._XetWatch`), it removes the partial files and goes on over HTTPS for the
rest of the process, but for files over 50 GB. Where the disk then lacks the
room for what is missing, the install ends with that error; what the Hub
refuses over HTTPS too, as without a login, ends it with the Hub's own. A
file read before the download (`Repository.file`) leaves a Xet that fails too.

huggingface_hub downloads on threads it joins, which finish their files
before an interrupt reaches the program, so the download runs on a thread of
its own (`hub._interruptible`) and Ctrl+C or SIGTERM stops the installer
within a fraction of a second: it unwinds its temporary files, its
`splash-target-*` folder in `$TMPDIR` among them, and ends without waiting
for those threads (a launcher that takes the stop passes it on as SIGTERM and
kills an installer still running 2 s later), and the repository's next download, or the desktop app's
next launch, removes the partial files they leave. A launcher run without writing bytecode (`-B` or
`PYTHONDONTWRITEBYTECODE`) sets `PYTHONDONTWRITEBYTECODE=1` in its environment
before `serve` starts anything, so the installer and the server write none
either, nor do the server's PDF workers, which start with `-B` and no
environment, and a packaged runtime inside a signed app gains no bytecode
beside what it ships. A packaged launcher, which the `splash` commands start
with `-s` and the app with `-I`, sets `PYTHONNOUSERSITE=1` there too: the
bundled Python would read the user's site-packages ahead of the packages the
runtime pins. The agents the agent commands start do not inherit it.

`hub.Repository.resolve` alone decides whether a start asks the Hub
([Revisions](server.md#revisions)), each request within `hub.HUB_TIMEOUT`:

- The installed commits: the assembly's links, sizes and modification times
  are checked and it starts. It is re-assembled first when the draft's repository moved (its
  default branch, or the branch `--draft-revision` names; a commit never
  moves) or
  this release changed the GGUF metadata adapter, from the snapshots it links
  (`assembly.source`), wherever `HF_HUB_CACHE` points now; if the new draft
  cannot be fetched or is not the family's ([Drafts](models.md#drafts)), the
  installed one is kept. One that serves text only though its family serves
  images, and has not recorded why (`upstream._lacks_tower`: Inkling-2-Mini's
  from 1.7.2) or recorded it of towers that read fewer sources than these
  (`families.TOWER_SOURCES`), is assembled again from the Hub's listing of its
  commit, to take its tower in ([Vision](models.md#vision)).
- A new commit: only changed files are downloaded, and of a GGUF or
  safetensors file another cached commit holds, only the tensors that changed
  (`install/delta.py`), the file checked against the SHA-256 the Hub lists;
  the new assembly replaces the installed one atomically once published.
- No answer, or a new commit that cannot be installed: the installed assembly
  starts, with one line naming the Hub's reason or, on stderr, the
  installation attempt that failed.
- A 40-hex `--revision`, or `--offline`: a verified installation starts
  without a request, but for one to assemble again for its family's tower, as
  above: under a 40-hex `--revision` its start asks for that commit's listing
  (`upstream._start_installed`).

A missing assembly, or one that no longer verifies, is built again. Without the
Hub it is built from a cached snapshot, of the commit the `--revision` names,
or else the one the installation recorded or pinned, or one the Hub cache
records for the branch. Where that record's snapshot lacks a GGUF the
selection's `:VARIANT` names, or its projector, as an interrupted download of
the branch's next commit leaves it, the newest cached snapshot that holds them
all stands in, named in the log (`upstream._cached_holding`); a selection that
names no variant, or another revision, never takes another snapshot. Splash downloads by
commit, which records no branch, so when the Hub names the commit of a
default branch, Splash records it as `refs/main`, as a download of the branch
does, once the cache holds that commit's files: when a download of them ends,
or when the Hub names the commit an installation records. A snapshot folder
alone is no sign of them, as a download that failed leaves the files it read
first. A model another Splash, such as a source checkout, installed from the
default branch installs here too. Another installation's pins stand in
only so, for a variant the recorded snapshot lacks, as a pin does not say
which revision it was installed for. Only files
downloaded before are available, which is enough to rebuild a damaged or
deleted assembly. `install/cached.py` installs this way every model the Hub
cache holds whole that Splash serves, leaving out what the installer refuses,
for the desktop app to offer: a GGUF by the ID `install/suggested-models.tsv`
gives it, or else by its folder or by its name past the model's,
`MODEL-VARIANT.gguf` as `OWNER/MODEL-GGUF:VARIANT`, an ID that selects it from
the Hub's listing too. A GGUF installed by another ID, as `:Q4_K_M` of
`MODEL.Q4_K_M.gguf` or without a variant, is not installed again: the scan
compares the names of the files an installation links, of whatever commit. The
installer never rewrites upstream files.

## Weight loading

Every start writes a model's target, draft and vision tensors into weight
images in memory (where the experts stream, the vision tower's only once an
image needs it, [expert store](#expert-store-and-regrowth)), in the layouts the kernels read: any vision tower in the
BF16 layout of its tower's encoder, the projections its source quantizes (an
Inkling projector's in Q8_0, a Muse Glimmer projector's in Q4_1 and Q8_0, an
MLX checkpoint's affine ones) as `MDGG0001` planes in it, and the target, safetensors or GGUF, and
the DFlash2 draft in the `MDGG0001` layout of the GGUF kernels ([MLX
targets](models.md#mlx-targets)). Each source adapter is a loader, which validates the
source's metadata and plans its images, and a writer:
`SafetensorsTargetLoader` (`SafetensorsTarget.cpp`, planned by
`SafetensorsImage.cpp`) and `GgufPreparation` for a safetensors target,
`DraftCheckpointLoader` (`DraftCheckpoint.cpp`) and `GgufPreparation`
for the draft, `GgufTargetLoader` (`GgufTarget.cpp`, planned by
`GgufImage.cpp`) and `GgufPreparation` for a GGUF target, `VisionLoader` and
`VisionPreparation` for a safetensors or GGUF vision tower. `GgufPreparation`
repacks GGUF blocks ([GGUF targets](models.md#gguf-targets)) and safetensors tensors
without requantization, but for the matrices of BF16 or F16 values the
projection kernels read, a GGUF's or a safetensors target's, and the F32
tensors a float kernel reads, which one rule plans (`gguf::weightForm`): 16-bit
routed experts MXFP8 holds exactly load as it, losslessly, and every other
16-bit projection, routed expert and head as the Q8_0 the reference GGUF
quantization (`quantize_row_q8_0_ref`) makes of its values under `--weights
auto`, or as stored under `--weights original`, the default ([MLX
targets](models.md#mlx-targets), [16-bit weights](models.md#16-bit-weights),
which names what loads otherwise than in 1.7.3); an F32 tensor of a float
kernel BF16 holds exactly loads as BF16 under either, losslessly ([GGUF
targets](models.md#gguf-targets)); it quantizes the
draft's BF16 projections
([Drafts](models.md#drafts)), and computes a safetensors target's GDN decay as
`float(-exp(double(A_log)))`, which may differ by one float ULP from MLX's float
exponential. llama.cpp's NVFP4 rows are rebuilt as NVFP4's native blocks of
256 elements, or, for a tensor whose rows are not whole 256-element blocks
(llama.cpp's are 64), as NVFP4's own form of 64-element blocks (`nvfp464`),
which differs from the 256 form only in its meta unit (four scales and `g`,
two groups wide): every tile reads both through the format list, as it reads
every format, and the planner chooses the form by a tensor's width
(`GgufImage.cpp` `imageFormat`). BF16 and F16 have such a form too (`bf1664`,
`f1664`: `g` per 64 values), which rows of 16-bit values kept as stored that
are not whole 256-value blocks take (`quant_float16_form`), as
Qwen3.8-Flash-Next's hyper-connection up projections of 320 inputs do under
`--weights original`, and so does FP8 (`fp8128`: `g` per 128 values), which a
block-scaled checkpoint's rows take, each 128 values of a row under the scale
of their 128 × 128 block (`gguf::TensorScale::blocks`; [Fine-grained FP8
targets](models.md#fine-grained-fp8-targets)), and FP8 rows of one `g` that
are not whole 256-value blocks. The integer checkpoints of GPTQ, AWQ,
AutoRound and compressed-tensors load into the zero-point formats
(`zp<b>g<g>`), whose native block the writer builds from each layout's codes,
scales and zero points (`readIntegerRows`: a GPTQ or AWQ tensor's codes,
stored along the columns, read as whole rows of it for a repack chunk's rows
at once) and whose kernels share the MLX affine formats' planes ([Integer
targets](models.md#integer-targets)). A checkpoint's routed experts are read
from whichever tensors hold them (`Builder::experts`): one stack, MLX's
`switch_mlp` or transformers' fused `experts.down_proj`, is one source; the
gate and up rows of `experts.gate_up_proj`, and a module of each expert's, are
a source each, whose 16-bit values take the form the whole stack's would. A
checkpoint's 16-bit n-gram table is its rows as stored, at any width, as a
GGUF's is, which a streamed table reads as `readRepackRows` reads rows as
stored (`quant_stored_row_bytes`). Every MoE layer's image holds its routed
experts' scales after them, F32 [3][experts] (`ImageBuilder::expertScales`):
a GGUF experts tensor's `.scale` as stored, whatever its type, and 1 for
experts without one, which the expert passes multiply their sums by
([GGUF targets](models.md#gguf-targets)); a checkpoint's, planned as values
(`ImageBuilder::ExpertScales`), its experts' global scales: Inkling 2's
release's amax over its denominator, MLX's `global_scale` over 6 × 448 or
`weight_scale_2` as stored ([Inkling 2's
checkpoints](models.md#inkling-2s-checkpoints)). A checkpoint's matrix the
image holds transposed (Inkling 2's static taps and relative bias, oMLX's
packed message gates) is written as its transpose's F32 values
(`Conversion::TransposeToFloat32`), its stored rows taken in reverse where it
keeps them last first (`RowOrder::reversed`).

Loading never rounds a target or vision weight but in the F32 values of
quantized tensors the kernels read unquantized, in the Q8_0 of 16-bit
projections, routed experts and heads under `--weights auto`, in the F32 quotient of an expert's global scale a checkpoint
holds as one (as llama.cpp's converter computes Inkling 2's `.scale`),
in the BF16 values of an MLX affine tower's position table, each the nearest
of its `s q + z`, and of an MLX affine module's F16 scales and biases, but for
a tower's 4-bit ones, which its image's Q4_1 planes hold
([Vision](models.md#vision)), in the min term of each group of a packed INT4
checkpoint's token table, which loads as Q4_K blocks (Muse Glimmer's `fractional_q4`, [Muse
Glimmer's checkpoints](models.md#muse-glimmers-checkpoints)), and
in two conversions: the GDN decay above and the RMSNorm weights below. The first are a safetensors
target's quantized shared-expert gate, and its quantized GDN alpha
or beta beside one of another format or an unquantized one, an MLX target's
([MLX targets](models.md#mlx-targets)) or a Model Optimizer, compressed-tensors
or fine-grained FP8 target's in NVFP4 or FP8, and a GGUF's quantized alpha or beta beside one of
another type, its quantized shared-expert gate and hyper-connection injection
weights, and its quantized tensors of a float projection (Inkling 2's
message gates, which its gates' kernels read as F32 rows, and its sink
projections), which the GPU decodes as GGML does.
In the second conversion, a
safetensors target's RMSNorm weight `w` stored 1 below the weight the norm
multiplies by, as transformers' checkpoints store theirs (Model Optimizer's,
compressed-tensors', fine-grained FP8's, GPTQ's, AWQ's, AutoRound's and the
16-bit releases', which a start tells by its q and k norms' mean), loads as
the F32 `1 + w` ([Model Optimizer targets](models.md#model-optimizer-targets)), which
can round where `|w| < 2^-16` or `|w| >= 2^24`. Muse Glimmer's checkpoints,
whose q and k norms have no weights to tell it by, store their layer norms
so, which its plan states by name, and its final norm's weights load as the F32 product of `w` and its
logits' multiplier, from a checkpoint or a GGUF, rounded once
(`Conversion::ScaledNorm`, [GGUF targets](models.md#gguf-targets)). Loading rounds the draft's
projections only as MLX's affine quantization does ([Drafts](models.md#drafts)). A
tensor it converts to BF16 (vision tensors stored as F32 or F16, a GGUF's
convolution taps and time-step bias) must be exactly representable in BF16;
otherwise loading fails,
naming the tensor and, for a vision tensor, its file. The hashes of the images
written from the test fixtures, in
`dev/tests/fixtures/weight-goldens/goldens.json`, fail the tests on any change
of their bytes; the README beside it gives the procedure for an intended
change.

`WeightImages` (`WeightImages.hpp`) holds a model's images, each in a Metal
buffer of its own that the weights are views of. Before any image is written,
the factory (`ModelFactory.cpp`) constructs the vision tower's loader
(`planVisionLoader`), the draft's and the target's, so every source's metadata
is checked first. A writer writes every byte of its image, zeroing alignment
and padding, as a new buffer's contents are undefined. Writers read their
sources uncached (`F_NOCACHE`), so the page cache keeps no second copy of the
model, on a thread per core (`parallelFor`); a thread stages at most 4 MiB of a
source at a time (1 MiB of a repack's rows, `kChunkReadBytes`, so that a chunk
keeps enough reads in flight for the disk's rate) or a transposed tensor whole,
and a GGUF image the rows of one chunk of a repack, at most 32 MiB
(`kGgufRepackStagingBytes`), for the `gguf_repack` kernel, which writes
the planes into the image. Rows that lie together in the file are read as the
whole pages they lie in (`readPages`), and the kernel reads them from their
place in the first page: an uncached read that starts inside a 4 KiB block of its
file passes through the file cache.
An image's writer holds two such stagings and
stages the next chunk while the GPU writes the last (`pipelineChunks`), so its
reads do not wait for the GPU. Once an image is written, its writer checks that no
source file it read was written since it was opened
(`WeightSource::checkUnchanged`), so a source changed in place fails the load
instead of mixing two versions. A start logs `Weights loaded in N s.`; loading
reads the sources at about the speed of the disk that holds them
([upstream loading](../dev/benchmarks/upstream-loading.md#loading-time)).

A start plans its memory before the weights load, and its arenas rest on
the target's formats ([memory and context](server.md#memory-and-context)), so it
first reads the target from its images unwritten: `WeightImages` loaded while
released reserves each image, a buffer of no memory whose views are handles
of their sizes, and the image's file reads the bytes its readers parse, its
header and descriptors, from the image's plan (`gguf::Image::fills`). The
target's loader and readers run as for a load and give every projection its
formats and sizes (`model::plannedTarget`): the routed experts read
with their layers' reserved images, which make no store, and a table that
may stream streams through its smallest row cache, as its whole image may
exceed the largest buffer, which a reservation is held to as well. The read
writes nothing, and what it holds goes before the weights load: the tables its
readers fill on the host, the resident experts' slot table, a rotated GGUF's
signs, a page each, and an adapter's weights. A restore writes an image loaded
while released as one released after it loaded. The tools that load a model take
the planner's inputs from the start's own function (`streamedMemoryInputs`).

At load time the engine validates the GGUF metadata, including the data
alignment (`general.alignment`, a power of two of 8 or more, as the GGUF spec
requires: the repack reads blocks as words) and the rotary embedding and norm
epsilon the kernels assume (`rope.freq_base`, `rope.dimension_count`, which a
Flint or Muse Glimmer GGUF, whose RoPE rotates whole heads, need not state,
`attention.layer_norm_rms_epsilon`, and no `rope.scaling.type` but `none`),
and plans the `MDGG0001` layout. A Flint GGUF's family keys hold its window,
leading dense layers, shared expert's slices, sigmoid router and normalized,
unscaled routing weights (`expert_weights_scale` 1) and its two layer
patterns to the family's, and a router bias (`exp_probs_b`), which its
blocks would not add, is refused. A family whose layer images are not one for
each layer the runtime runs plans through its own `ggufTargetPlan`
(`GgufTarget.hpp`): the count of its layer images, its metadata checked key by
key (`gguf::MetadataCheck`, which the shared check is written with), and the
sections each image holds, which the shared planner lays out
(`gguf::planTargetImages`, `gguf::Section`); a section of F32 values may
gather them from rows of tensors that every layer's share
(`Section::gathered`, one copy a part, `ImageBuilder::gather`). Inkling 2's
(`Inkling2LoopGguf.cpp`) plans its 24 weight layers, which its steps run as 48
applications.
`GgufPreparation` stages whole rows in image order on the CPU within the
staging bound and runs the `gguf_repack` kernel, which writes their planes
into the image. Embeddings and F32 sections are copied in bounded steps; the
F32 values of a quantized tensor the kernels read unquantized are written the
same way by the format's fp32 gather (`gguf_embed_f32_<format>`), the decode
its token gather rounds to bf16.

Each image's record (`WeightFileRecord`) names what it was written from: the
SHA-256 of the record of every source file's digest, the assembly's
`model.json`, which the installer verifies at every start
(`ModelDescriptor::sourceIdentity`). The weight manifest fingerprints `/status`
reports (`loaded_model_layout_sha256`, `target_model_sha256`) cover it, so
models of one layout from different sources never share a fingerprint.

Runtime admission counts the images exactly once (`streamableWeights`, which
the runtime oracle and `weight-digests` use too). Before loading, startup
refuses a model whose images, with the pipeline and runtime reserves, one
lane's state, the KV runway and any disk tier state staging, exceed the hard
budget, so a model that can never fit is not loaded.

When the idle release passes without a request, the memory control between
commands has the engine release the images' memory (`Engine::releaseIdleWeights`,
`WeightResidency`, `WeightImages::release`): their buffers are freed, the
weights' views stay the same handles, and a command that binds released memory
fails (`MetalBackend::releaseMemory`). The runtime's step scratch goes with
them (`model::StepScratch`): the prefill and decode arenas and a target's own
scratch, which hold nothing between requests but what their owners wrote
before any step ran, 1,571 of the 1,818 MiB an idle Qwen4-35B-A3B kept at four
lanes and a 256K context. While it then holds no request, the
engine gives back its prefix cache as well, written to the SSD cache first
where that cache takes the writes ([memory rules](#memory-rules)). The next
request waits while the same
writers write the images again (`WeightImages::restore`), the engine taking back
an image per tick and writing it on a thread of its own, so that the loop keeps
answering status and cancellations however long an image takes: Flash-Next's
PLE table loaded whole (`--ple-memory off`) is one image of 28.8 GB, whose write
from a disk slower than about 1 GB/s outlasts the 30 s within which the server
stops an engine that leaves a status request unanswered
(`supervision::kLoopStall`). While an image is written, which may allocate and
run commands on the backend, the tick only ends requests at their deadlines and
the control pass waits; between images the tick also collects the transfers
that land and writes restore points behind (`Engine::tick`). The restore takes
about as long as the load at startup and logs `Weights restored in
N s`. The governor admits each image's memory
(`MemoryGovernor::allocationAdmission`) as memory the waiting requests need:
neither the host's margins nor macOS's warning refuse it, as for a request in
service, and it fits the engine's limit, since the cache does not grow while the
engine holds no request; critical pressure refuses it, and so does a Mac where
other programs hold too much memory wired ([host rule](#memory-claims)). The step
scratch comes back next, in one part, and its owners write again what they wrote at
construction (the RoPE frequencies, the counters and rows that steps leave
zero), so the next request finds what a start's first request does. The [expert
store](server.md#streamed-experts) comes back after it at its floor: its floor
chunks and staging in one part, which fits as the images do, since they were
live when it was released. Its elastic chunks stay released, and the control
pass takes them back as it does any chunk given back; the store comes last so
that its growth never takes the memory every step needs. A refused image, or
one the driver or its writer cannot allocate, stays released, and the images
before it stay. The
requests wait for memory as a start refused memory does, each on its own clock,
counted in `admission.waiting_memory`: the image is tried again at every tick,
at least every 0.1 s, and a request fails with `resource_timeout` once the try
at or past the 30 s resource wait since its first refusal after the last image
that came back is refused too; the log says `Weights wait for memory to be
restored`. Once the weights are back, a request refused memory at its start
waits afresh from that refusal. Once no request waits, the restore goes on while
memory admits it without the waiting requests' mark, and a refused image ends
it: the images it wrote back are released, and `weights.restore_failures` counts
it if a request waiting for it failed for want of memory. Either way the next
request starts over from the first image. Any other failure (a read error, a
source written in place) stops the engine, which the server starts again. With
the [Neural Engine split](#neural-engine-prefill), the release unloads its
program after the images, and the restore loads it again in one tick more, after
the last image (`ReleasableMemory`).

### Explicit weights release

`POST /v1/memory/release` asks the engine for the same release without waiting
for the timer: the server sends a `ReleaseRequest` frame, and the engine,
between commands, releases the weights when it holds no request and no restore
is under way, then answers with its status document
(`NativeRuntime::handleRelease`). Nothing else changes: the next request
restores the weights as after the idle release (`Weights restored in N s`), the
cache is given back as after it (who takes what, below), and `--idle-release off`
does not stop it, so a host that shares the Mac with other memory-heavy work can
take the weights' memory back on demand instead of on a timer. The server
answers `200` when the document says the weights are released and not being
restored (`weights.released` and not `weights.restoring`, as a restore leaves
them released until its last image is back), whether this request released
them or they already were. An engine serving a request or restoring its weights
keeps them, and the server answers `409 engine_busy`. An engine that does not
answer within 5 s, as while it runs a long command, gets `503 engine_busy`, and
while the engine restarts or the server stops the release gets
`503 engine_recovering` or `server_shutdown`, and once the engine has stopped
for good, before the server exits, `500 engine_failed`, as other requests do.
The request
takes no body:

```sh
curl -X POST http://127.0.0.1:8000/v1/memory/release
```

`loadQwenTarget` (`QwenTargetLoader.hpp`) reads a target's images
(`QwenTargetFiles`: the images `SafetensorsTargetLoader` or `GgufTargetLoader` plans)
through `BlockTargetFormat`, which reads each tensor as one block-quantized
`QuantizedSegment` (a fused projection's tensors in output column order), the
norms as F32 (bf16 for an MLX checkpoint), and keeps the GDN output projection's
input in the source's value-head order, llama.cpp's tiled or MLX's grouped.
Every family's layout derives `QwenHybridLayout`, whose validator
(`requireQwenLayout`) it shares.

A family's target is a `QwenTarget` (`QwenTarget.hpp`) composed of the blocks
every Qwen target shares: a step's checks and plans, the GDN and attention
mixers, the FFNs of a residual of one row (a dense SwiGLU and a MoE block's
routing and experts), the draft's captures and the normed head. The Qwen3.5
architecture's target (`Qwen3_5Target`, `QwenTarget.cpp`), which Flint's
layers run too, and the Qwen4 architecture's (`Qwen4ExpTarget`) each compose them into
their own layer loop. What a family changes in a block is a value of its layout
(`QwenTargetDimensions`), read by the shared block rather than branched on: an
attention layer's variant (`QwenTargetGeometry::attentionVariant`: rotated by
the target's RoPE unless `unrotatedLayers` names it, over a sliding window of
`slidingWindow` keys where `slidingLayers` does), for which a step plans the
windowed layers apart; the learned sinks, which a layer's
`QwenAttentionWeights` carry where its geometry adds them; the MoE router and
the shared expert's slices and gate (`QwenTargetDimensions::moeBlockShape`);
and the leading layers of a MoE target whose FFN is dense
(`leadingDenseLayers`), whose blocks, and streamed experts, are the MoE layers'
alone. The output gate (`attentionGate`) and the RoPE pairs (`rotaryPairs`) are
values the attention kernels compile with their geometry (`kCompiledAttention`),
to which a target holds its layout's (`PagedAttention::compiles`). Flint
(`Flint.hpp`) has no GDN layers (`fullAttentionPeriod` 1): its 49 layers
attend, 35 over a window of the 512 keys before a row's with RoPE over whole
heads and 14 over every key without RoPE, each with its sinks; its first two
layers' FFN is dense and the others' a MoE of a sigmoid router and an ungated
shared expert of two slices; its norms are plain, as its GGUFs store them. Its
layer images (`QwenHybridSections.hpp`) hold its input norm, attention, sinks,
the norm before its FFN and its FFN, which `loadTargetWeights` reads with the
Qwen readers. Inkling 2 (`Inkling2Loop.hpp`) states the shared dimensions
as the layers its steps run, one per layer application, every one attending,
and keeps its weight layers, its loop's schedule (`Inkling2LoopSchedule`) and
its own values in its layout; its loader reads a layer image a weight
layer, and its target (`Inkling2LoopTarget.hpp`) runs its own operators; a
decode step's MoE combine also runs the FFN's convolution along the lanes'
trees, in the combine's dispatch, a lane's rows a threadgroup's, which pass
their combined values through threadgroup memory
(`ops::MoE::addCombineConvolution`): the bits the combine and the convolution
write apart. Its FFN mix likewise runs the mixer's output convolution, each
row's threadgroup its row's before it mixes it, a thread the four columns it
then mixes (`ops::BlockResidualStates::convolution`, the `_convolved`
kernels): the bits of that convolution's dispatch, which a prompt chunk still
runs, and 48 dispatches fewer a cycle. The mixes and the gates spell their
contraction, which Apple11's compiler otherwise chose differently in two
kernels of the same sums.

Every mix runs a threadgroup a row, a thread four of its columns, which holds
its four values of each state in registers through the row's three passes
(`kernels/shared/block_residual_mix.metal`): it reads a state once, where a
thread of many columns read each a pass. A later pass's application's mix also
mixes the pass before's two states into its four messages, which it does not
store: it leaves each row's scalars, the messages' coefficients of the two
states and the inverse RMS of each message and mixed input
(`MessageGateRow`, 64 bytes a row), and the message gates mix the messages
again from the states' bf16 rows. Stored as fp32 rows, the messages took four
times the states' bytes to write and then to read, and a 2,048-row chunk's
scratch held 75 MB of them.

A call of message gates runs in two dispatches (`ops::MessageGate`), the down
projection and the rest, each in tiles of rows on simdgroup matrix products
or, of BF16 gates, on the neural accelerators of Apple10 and Apple11. Few rows
read as many bytes of weights as a tile's, so their down projection's inputs
are shared among up to eighteen workers and the rest's columns among six
threadgroups, or four, the last of which to finish writes the rows; many rows
keep a tile's gated values in one threadgroup's registers until their norm is
known. The plan (`ops::MessageGate::plan`) takes the kernels, the splits and
the slices from the device's row (`MessageGateCalibration`) by the call's
gated rows a core, so that a lane's gates, as its relative attention, may add
their sums in another order as other lanes join its step. The decode step
classes split where a step's gates change kernels, as its layout states them
(`ops::DecodeRowKernels`, `ops::ExecutionPlans::decodeRowClasses`): the
start creates each class's kernels from its last rows alone, so where
kernels change inside a class, or among a prompt chunk's rows, a start's graphs
name them all (`CommandGraph::prepareAlternates`), as the bf16 prefill tile's
own stages and the shared one (`ops::prefillSharesStage`), and relative
attention's bf16 and INT8 queries, which follow the history
(`RelativeAttentionPlan::alternate`).
A decode step projects the keys and values of one row (a
sliding layer's, but where messages gate its inputs apart) as one projection
of the two tensors side by side (`keyValueProjection`,
`ops::Projection::sideBySide`), on one tensor's own plan, so each tensor's
columns are the bits of its own projection, in one dispatch from one prepared
input. A layer's keys and values convolve in one dispatch
(`ops::ShortConvolution::addConvolutionPair`), each the bits of its own
dispatch, a pair from one projection's rows reading them as views
(`ShortConvBuffers::inputStride`, `inputColumn`). A thread of a convolution
takes four channels, and of a prompt chunk 16 rows, each of which it reads
once and passes down to the three rows after it that its taps weigh. Its draft reads it as its
producer captured it
(`QwenTargetDimensions`'s `draftReadsLayerInputs`): the target captures, at
an id the draft reads, the rows passed into that application, its block
residual's partial sum before it, and at id 48 the final norm's rows the
head reads; its draft's own rows are the token table's through the table's
norm (`draftEmbeddingNorm`, `QwenTarget::addDraftEmbedding`); and the
draft's logits take the head's finish, no padding row and the softcap after
the selector's edges (`logitSoftcap`, `vocabularyTokens`, `DFlashDraft`).

Every source loads into block planes: `Projection`, `BlockMoeWeights` and
`EmbeddingWeights` (`runtime/ops/Weights.hpp`, `MoE.hpp`) hold them whatever
the source container, and represent different operator contracts. Arena
sizing collects each projection's shape and reserves the vocabulary head, and
the draft's view of its rows ([Drafts](models.md#drafts)), only for decode.

## Kernels

Every tensor keeps its stored format: the F32 norm multipliers, GDN decay,
shared-expert scalar gate, and GDN alpha/beta when a file stores them as F32
stay F32 and run in fp32, as llama.cpp keeps them. The MoE router runs in fp32
in the format its checkpoint holds it: a GGUF's F32 or BF16 values, or the
native rows of a quantized router (an MLX checkpoint's 8-bit affine one), each
weight the fp32 value the token gather decodes, so its scores are those of the
F32 tensor of its values bit for bit (Apple10 prefill chunks multiply the
router and alpha/beta on the neural accelerator as three bf16 parts per weight
that sum to it exactly, so only fp32 accumulation rounds). Its scores pick the
experts, so it stays off the block tiles, which round the weights to half. The
GDN convolution and time-step bias become bf16 under
the exact rule.

The last layer of a prefill command outputs only the rows something reads
(`QwenTarget::planOutputRows`; Inkling 2's outputs every row): one row per
sequence, its last (the head's input and the finiteness check), unless the draft
reads that layer. Every row still writes its KV. The tile that holds each read
row attends on its sequence's split count and kernels, or of a chunk in parts
(kernel selection, rule 5) the part of its last rows alone, in the splits a
chunk of one row takes (`PagedAttention::lastTiles`); the attention writes the
read rows compacted (`AttentionOutput::Last`), and its o-projection, norm and
FFN run on them, on the chunk's projection configurations (`Linear::plan` of a
chunk's rows). On the Qwen4 architecture only that tile's rows select blocks,
and the read rows' streams move to the front, where the FFN's mix and the final
one run on them. So a dense target's read rows keep their bits where the GPU
runs the layer and the chunk attends in tiles; a part's splits sum its rows in
another order. A MoE block runs the plan of the read rows, whose routes then see
fewer rows of their experts and sum in another order (abi/MoE.h), so a MoE
target's read rows are not bitwise the whole chunk's: their next-token KL is
about 1e-8, and 7e-6 on Qwen4-35B-A3B. That model's prompts beside others, or
cut elsewhere, move it by 0.02 where a reply goes on and 0.2 where a document
breaks off, with no loss on the true tokens. The Neural Engine split, which
takes whole chunks, leaves the read rows to the GPU, so in a chunk it takes
their last FFN rounds as the GPU's alone.

A prompt's GDN scan carries each value head's 128 x 128 fp32 state through a
chunk's rows (`kernels/prefill/gdn.metal`): a row decays the state, reads it
with its key, adds its update and reads it with its query, four passes over the
state a row on the ALUs. A long enough run (kernel selection, rule 6) scans in
blocks of 16 rows instead, on Apple10 and Apple11 on the neural accelerators
(`kernels/prefill/gdn_blocks.metal`, `metal/abi/GDN.h`). What a block's rows
read of the state before the block is one matrix product with their keys and
queries; their updates follow from it through coefficients that depend on the
block's keys, queries and gates alone, which the pass before the scan finds
(`prefill_gdn_prepare_blocks`, `common/gdn_solve.h`): a threadgroup takes a
block of a key head from the packed rows to its value heads' coefficients, so
that neither the gates nor the products of the keys leave it; and the updates
reach the state as another product with the keys. The accelerators take no fp32
operand at their rate, so each fp32 operand enters as two half parts, which lose
at most a unit of its last place, and the sums are fp32. A state stays in the
sums of its simdgroup through the chunk, or in those of two that hold half of
its columns each (`prefill_gdn_scan_blocks_halves`), each row scaled by a power
of two that follows a bound on its growth. Apple9, which has no accelerators,
runs the same blocks on its ALUs (`kernels/prefill/gdn_blocks_alu.metal`), in
`simdgroup_matrix` products that take fp32 whole: three passes over the state a
row, none of which waits for a row's reduction.

Where a decay lies just under one, the scan by rows drifts from the recurrence,
as its product with the state rounds the same way every row; the scan in blocks,
which rounds it once a block, drifts far less. What a block's rows write over
under the same key stays in the state to some 2^-24 of its loudest value until
the next block, where the scan by rows reads what its rounding left and writes
that over within two rows. The gate divides a row's outputs of a head by the
root of their mean square plus 1e-6, so it tells where a head falls silent.
`gdn-metal` holds the scan in blocks to the error of the scan by rows on the
same inputs, at every length of a last block, and any output to 2^-21 of the
most its state row can give, or after values written over to 2^-18.

A decode step's rows are laid out on the GPU by its draft's selector
(`ops::DraftSelector::addVerifyRows`): each lane's first row among the step's
packed rows and its row count (`SplashLaneRows`, `DecodeTensor::LaneLayout`),
the best rows of the lanes' trees that the step holds, every one of which the
lane verifies. The host fixes only the step's rows and a lane's most
(`ops::StepRows`, `ops::verifyLaneCap`), which the grids span; where the
trees hold fewer rows than the step, its rows past the lanes' belong to no
lane, which no kernel selects, attends, retains or routes through the MoE
experts, and which carry lane 0's anchor, as the embedding gathers by token
(the projections compute them unread, as a tile's spare rows). The step's
token selection and its penalties and thinking cutoffs, acceptance and the
draft's context commit read the layout on the GPU and take a lane's rows; the
first token after a prompt is selected from, and written at, the lane's one
row, whose layout its selection writes first (`decode_sample_first_rows`), and
the Qwen4 families' n-gram hash reads it too, hashing a row's n-grams along
its path and a row of no lane's as lane 0's anchor's, so that the PLE gathers
valid table rows for it, which a streamed table stages already; so do the GDN
decode, the target's attention (`ops::AttentionRows`),
the Qwen4 families' block indexer (its projection, pool, selection and
commit) and PLE convolution and commit, one dispatch for every lane on grids
up to the lane cap (`ops::LayoutRows`), a prompt chunk's projection and
convolution by the layout its host writes, and a MoE step's verified routing
(`ops::MoeBuffers::laneRows`). A decode step holds the rows the host chose
for its cycle before encoding it (`model::StepCosts::choose`): the T, from
a row a lane to sixteen, 512 at most (`ExecutionLimits::stepRows`), with the
most expected accepted tokens over the cost
of a step of T rows, from each lane's chances (its draft's rows' estimates in
its last cycle and its host chain's) and the cost the start measured for the
class of steps T falls in (`ops::ExecutionPlans::decodeRowClasses`), or took
from the line between the classes about it (Apple9's staged rows,
`betweenRowClasses`; a target of oQh projections
measures each class of 32 rows past 64, whose halves of the prefill tile those
compute), plus, for
each of the step's passes over a thousand tokens of a lane's history, the
cost k its cycles fit (`model::StepCosts::observeContext`), and, while a
prefill of the cycle's priority waits, among the T whose cost
is within G, the decode gap target (`SchedulerConfig::decodeGapMilliseconds`,
`BatchPlan::cycleBoundMilliseconds`), or a row a lane where no more rows are;
a lane holds at most eight of them unless the lanes' chances give one lane
more, and sixteen then, which the selector packs in lane order. Beside other
requests' prefill a stream waits about a prefill unit and a decode cycle
between its tokens: the bound holds the cycle's part too, where eight
rows a lane would not, 512 rows at 64 lanes, past G on a 48 GB M5 Pro's
Qwen3.8-27B, whose step of 256 rows took 643 ms before 1.9.0's last kernels.
It is a trade-off: a bounded cycle verifies fewer rows, so its
lanes take fewer tokens a cycle, for a shorter wait between a stream's tokens
and prefill's share of the time. A unit of G owes decode its share of G (250
ms at the default share of 0.5 and G of 500 ms), and a cycle longer than that
clears the debt and keeps nothing over: an unbounded 1 s cycle after each
G-long unit leaves prefill a third of the time where its share gives it two
thirds, and one bounded at G, its cost as predicted, about a half or more;
after a shorter unit it can keep less. The bound is G, so a smaller
`--decode-gap` shortens the cycles beside a prompt as well as its units.
With no such prefill waiting a cycle takes the rows its costs
choose. Beside one, the bound binds at any lanes where a cycle's predicted
cost passes it, at one to eight lanes too on a long history or a slower Mac;
`--verify-rows all`'s cycles, those of a lane count no table prices, and
those a streamed-expert target's cost line sizes take no bound.

A decode step's target forward is the prompt forward (`QwenTarget::addPrefill`
over a chunk whose `decode` names the step's own buffers,
`QwenTargetDecodeBuffers`): its lanes are the chunk's sequences, each of the
cycle's lane cap of rows at most, which the layout places, its rows the
step's, through the same layer loop (`addPrefillLayers`), plans by its rows
(a decode step's, whose int8 paths are kernel selection's rule 1),
attention, dense FFN and MoE load and passes (a decode step's load serves a
group of one step). It differs where the work does: its GDN layers run the
decode scan from each lane's state along its tree into the tape of the cell it
writes, where a prompt sequence scans its rows from its states into theirs; its
attention over spilled K/V reads the lists those reads locate, where a prompt
sequence's reads staging; its MoE routes its lanes' rows alone; every
row is read, so the forward's end runs the head over every row and the draft
captures every row of the layers it reads; and the Neural Engine split takes
prompt chunks alone. Norms and producers write each projection's input as its
plan takes it, the register tile's table on the decode tiles, a prompt
chunk's as a decode step's but for its GDN's output, whose projection prepares
its own. A
lane's verify block is a tree (`metal/abi/VerifyTree.h`, a row's parent,
depth and ancestors' mask), which the draft's selector writes with
each row's token, its verify input: a row's penalties count the draft tokens
of its path, a thinking cutoff applies by depth, acceptance follows from the
anchor the child whose token is its row's selection, and the draft's context
commit takes the retained path's rows in order (the mask acceptance writes,
`DecodeTensor::RetainedRows`). The draft's own block is of eight rows a lane,
or, for a lane alone on an M5 or later Mac, of sixteen where the draft was
trained on as many (`ExecutionPlans::draftBlockRows`), and a lane's draft RoPE
rows hold its verify block's positions, of which the draft's rows take the first
and the context commit one a retained row. The target's RoPE rows of a cycle
follow the selector's layout: after it, each packed row's at its lane's anchor
position plus the row's depth (`ops::RoPE::addTreeTables`,
`rope_build_tree_tables`), as `rope_build_tables` makes a row at that position,
bit for bit (`rope-tables`), so a tree row off its lane's first chain rotates at
its own position; the cycle's start builds the draft's rows alone.

A lane's verify block holds up to 16 rows (`SPLASH_TARGET_VERIFY_ROWS`): its
anchor and the rows proposed after it, a tree, each row's place in it (its
ancestors, parent and depth, `metal/abi/VerifyTree.h`) one entry per packed
row, as many as the cycle's step gives the lane (above). What
a cycle may hold follows the block's 16 rows: the KV it writes past the context
(`SPLASH_SPECULATIVE_SCRATCH_TOKENS`, 15), the KV the engine holds for a lane's
cycle and its reply captures, a block-sparse target's verify rows
(`SparseKvShape::verifyRows`), and the decode arena: the rows of the widest step
the start's lanes may take (64 at four lanes), which `DecodeArena::rows` views by
a lane's `ops::LaneRows`, and the MoE plan of every step of as many or fewer
(`ExecutionPlans::moeWorkspace`). The GDN decode (`verify_gdn_fused`)
reads each lane's block from the device (`SplashLaneRows`) and its rows' tree.
A chain of up to four rows advances the state row by row; a longer one's rows
and a tree's each read the state before the block along their own path, the
row's query carried up the path to the anchor (output = S z + the sum of each
path row's value times its coefficient), with no state per row and eight rows a
matrix product, and every row's convolution reads its path's tokens. Every row
goes to the tape of the cell the step writes, after the cell's state
(`GdnStateLayout::runningCellBytes`), and the lane's next step, which reads
that cell, folds the path it accepted, a row mask, into the state. A lane's two
cells and their tapes are allocated, pooled and released together, so a
configured lane that runs nothing holds no tape, and the step reaches both
cells' states and tapes through its lane table, four buffers a lane. Its
kernels hold eight rows of a lane's block and of its pending path
(`SPLASH_GDN_NARROW_ROWS`), or sixteen (`_r16`) for a step whose lanes may hold
more (`ops::verifyLaneCap`) or one of whose lanes has a pending path of more,
as a step of eight rows a lane after one of sixteen may
(`ops::GDN::addDecode`); a pending path of at most eight rows runs on the 8-row
kernels whichever of its block's sixteen rows it holds. Over chains of up to
eight rows the 16-row kernels take up to 5% longer, for their threadgroup
memory. Attention stores a block's K/V at the slots of its rows, so that
siblings never collide, and attends a tree row (`SplashAttentionParams::trees`,
the dense and the sparse splits alike) to its position's window of the history
(the anchor's position plus its depth) and, of its block, its ancestors and
itself; a row of a block's second tile reads its ancestors' K/V from the slots
the q/k projection wrote before the attention. After acceptance the cycle moves
each lane's accepted path's K/V to the slots of their depths in every attention
layer (`ops::PagedAttention::addPathCommit`, reading acceptance's
`RetainedRows`), which moves nothing for a chain's path. The Qwen4 families'
block indexer reads the same layout and keeps each row to its path
([Sparse attention](#sparse-attention)).

### Shader validation

The Metal tests run under shader validation (`MTL_SHADER_VALIDATION=1`), which
checks every access against its buffer in kernels it compiles instrumented. On
macOS 27 it also loses values a lane holds in registers or its own arrays: sums
stored as zero, a load through a parameter's address that a closure held read as
zero, a whole row group computed wrong, on the 12-core M6 even alone on the GPU.
No kernel does so in a run without it ([kernel tests](#code-and-api-boundaries)
compare bits without it); on M5 GPUs a trial kernel did that stored each sum of
a product through a call the compiler had kept, so nothing that takes a
product's running output may stay a call. Kernels take shapes that keep them right under it, each noted
where it is with its symptom, machine and cost: sums moved into threadgroup
memory before their device stores (`gguf_prefill_rows`), fewer values held in a
lane (the GDN decode fold of a cached state), helpers kept out of line (the MoE
passes' column tiles, `moe_column_sums`, and staged gate/up tiles), parameters
captured by value (`gguf_decode_int8`), group offsets taken past the first row
group (`gguf_decode`), the partitions' sums read by component (`split_add`),
staged K partitions that start on an even step (`stagedTakesSplits`), a dispatch
a format on Apple9's prefill tile, Q8_0's d
loaded at the int8 tile's fold (2-11% of the 35B's projections' time), IQ1_M's
scales parsed by each lane and the matmul lanes' element offsets in 32 bits
(`MatmulLaneQuads::offset`). A validated failure is first run alone and without
validation: one that shows only under validation changes no arithmetic, and
plain runs judge the numbers. They alone do for the prefill tiles that
`test::validationKeeps` leaves out and for a prompt chunk's pairs of rows, where it
loses sums of the second row on the 32-core M5 Max and the M6, other ones in
each run, while 100 plain runs give the same bits on both; a lane that holds
one product's sums at a time loses them less often, for 7-9% more time. A shape
goes once a macOS release passes the validated suite without it on Apple9,
Apple10 and Apple11, where its cost is measured again.

### Kernel selection

Three pieces choose every kernel configuration, and nothing else in the
engine or the models branches on the GPU:

- `DeviceCapabilities` (`runtime/metal/DeviceCapabilities.hpp`) describes the
  device: its class (`gpuClass()`: Apple9, family 9, whose matrix operations
  share the FP32 pipe; Apple10, family 10, a neural accelerator per core;
  Apple11, family 11 and later, which takes Apple10's rows but for its
  projections' (`kApple11Projection`) and, among the experts', the rows to which
  grid lookup formats chain their passes and the wider oQh tiles, so what this
  page says of Apple10 holds for it unless it names Apple11) and the cores
  kernel policy plans for (`plannedGpuCores()`, the reported count or 32 when
  IORegistry reports none, a fallback rather than a calibrated optimum).
- `KernelCalibration` (`runtime/ops/KernelCalibration.hpp`) holds every
  measured constant of selection as data, one row per class and, where a
  measurement says so, per core range (`KernelCalibration::of`, the one place
  that picks a row by class). A class also says which elements of a `matmul2d`
  each SIMD lane holds (`MatmulLanes`): most tiles on Apple10 and Apple11, and
  relative attention on Apple9, place operands or read sums by it rather than
  ask Metal (`kernels/common/matmul_lanes.h`). Apple's headers call that layout
  implementation defined and no start checks it: a macOS that changed it would
  turn answers wrong without an error, so run `make test-engine-metal` on every
  new macOS and GPU family first.
- `KernelSelection` (`runtime/ops/KernelSelection.{hpp,cpp}`) holds one rule
  per operator family over that row: `selectProjection` for dense GGUF
  projections, `selectFloatPlan` for float projections and `selectMoe` for MoE
  blocks. `Linear` and `ExecutionPlans` hold the device's calibration and plan
  through them.

One setting sits beside the measured row: `Int8Activations`
(`runtime/ops/Linear.hpp`; `splash serve --activations`, on at `auto`, off at `bf16`; where a start gives neither,
its model's family's default, `QwenTargetDimensions::activations`: `auto` for every family but Inkling-2, whose
next tokens it moves most ([precision](#precision))),
whether a plan may round activations to int8 where an int8-activation path of
rules 1, 2, 4 and 5 takes them. The engine decides it once for `ExecutionPlans`,
whose `Linear` holds it beside the calibration for `selectProjection` and
whose attention and MoE plans read it too. Off, no chunk runs the int8 prefill
tile or the int8 expert passes, no decode plan the int8 decode tiles and no
attention split INT8 queries: each runs its bf16 tile or kernel, so every
activation stays bf16 (`kernel-selection` checks this for
every plan on every device) but the codes that rank a long history's blocks
(`ExecutionPlans::indexerCodes`) and the 16-bit integer queries and weights of
paired block lists ([sparse attention](#sparse-attention)). The KV cache keeps `--kv-format` either way.
On a GPU with int8 prefill paths it also sets the element of a hyper-connected
target's residual streams (`ExecutionPlans::hyperStreamElement`; Qwen4-35B-A3B and
Qwen3.8-Flash-Next): bf16 on, which rounds each addition to a stream, for 3 to 4% less GPU time of a prompt
(1.4K and 8K tokens of Qwen4-35B-A3B, 32-core M5 Max), and fp32 off.

The rules:

1. *Projection, many rows.* On Apple10 and Apple11 a bf16 plan's tile follows
   its rows, its grid and its weights, a prefill chunk's and a decode step's
   alike: one or two rows run the column tile, up to 32 the matrix tile, and
   more the prefill tile where its row groups hold six threadgroups a core or
   more, else the matrix tile still (`ops::prefillTakes`, `MatrixLaw`). The
   prefill tile (`gguf_prefill_<format>_<e>`) is the staged decode tile's
   threadgroup, two simdgroups that each stage their own 32 columns and wait
   for no other, over row groups of 48 rows and the last one or two of 32
   (`ops::prefillWholeGroups`; of 32 alone where those would leave cores idle),
   which compute no 16-row fragment the plan does not reach into. It decodes a
   weight once for 48 rows where the matrix tile does for 32, but its
   threadgroups are few and long, so that a grid of few columns keeps the
   matrix tile for more rows: the 27B's gate/up in Q5_K leaves it past 32 rows
   on a 12-core M6 and a 16-core M5 Pro, its down projection past 64 on the M5
   Pro and 96 on a 32-core M5 Max, and Flash-Next's hyper-connection down
   projection (320 columns) past 640 on the M6. Weights of at most four bits
   without a lookup (`ops::lightDecode`) leave less decoding to share, and the
   two row groups of 32 of a plan of 49 to 64 rows share none: of 4096 inputs
   and more they take it in several row groups from 28 threadgroups a core. On
   Apple10 GPUs of 32 cores or more a plan of 4096 inputs or more also stays on
   the matrix tile up to 80 rows a byte of weight, as long as its time is the
   memory's. Where the tiles cross they take about as long, and a bound falls on
   the last rows of a class of a step's rows
   (`ExecutionPlans::decodeRowClasses`), so that a class runs one set of
   kernels. With int8 activations on, a prefill chunk's plan of more than 64
   rows runs the [int8-activation tile](#int8-activation-prefill) where it takes
   every quantized segment and has at least 512 inputs and outputs.

   Every row group of the prefill tile reads the weights it multiplies. Two lie
   side by side beside each column tile, and all of a plan of three or four
   where the weights ask the memory for more than it delivers
   (`ops::prefillWalk`), so that they stream from memory once for those. Weights
   that still outrun it so (16-bit ones; on Apple11 8-bit ones of more than 8192
   inputs) run over tiles of 128 rows whose four simdgroups share one stage
   (`gguf_prefill_shared_<format>_<e>`, of formats of 8 bits and more), where
   those fill the cores (`ops::prefillSharesStage`, `SharedStageLaw`).

   On Apple9 a plan of more than 192 rows (`ops::kMaximumStagedRows`) runs the
   prefill tile, unsplit. Apple9 runs a chunk of up to 192 rows as
   a decode step of its rows does, on the staged tile's row groups, split along
   K where their grid leaves cores short: a split row's outputs differ from the
   prefill tile's as a decode step's do (the order of accumulation), and the
   prefill arena holds the partials. Where its whole groups fill the cores, the
   prefill tile takes unsplit plans of more than 128 rows where it stores no
   more rows than those, at 145 to 160 and past 168
   (`ops::unsplitLeavesRowGroups`). Past 64 rows it also takes a
   hyper-connection's up projection on any grid, as it applies the mix in the
   same dispatch.

   No request's projections round their activations in decode because others
   share its step, as its attention's queries may (rule 5). For most families a
   step's plans take no int8 prefill path, the tile nor rule 4's int8 passes,
   whatever its rows (`ops::StepKind`, `ExecutionPlans::decodeLinear`), and round
   only on the int8 decode tiles, on Apple10 a rotated PQ2_0 unit's plans of 3
   rows or more (rule 2). A family trained with int8 inputs of its projections
   (`QwenTargetDimensions::int8EveryStep`: Muse Glimmer) rounds them in every
   step instead, a request's alone too (`Int8Activations::EveryStep`): a plan of
   up to 32 rows whose segments' codes a simdgroup reads from the planes runs the
   [matrix tile's int8 form](#int8-activation-prefill), one of more rows the int8
   prefill tile. A draft's own layers keep bf16, as int8 took an M6 no less time a
   cycle there; its head, the target's weights, runs the target's plans. A gate/up pair of
   more than 64 rows runs as a gate plan and an up plan that applies silu(gate)
   (`Linear::addGateUp`), the draft's past eight lanes too, but for up to 512 rows
   of uniform Q4_K that Apple10's int8 tile, not Apple11's, takes in one pass
   (`ops::int8PairTakes`).
   A projection of several segments and no epilogue runs them in one dispatch on
   the prefill tile, of one format or several (`gguf_prefill_fused`), but one a
   format on Apple9 and wherever one of them runs on the shared stage or the
   rows are fp32; the int8 tile runs a GEMM dispatch per format, at every
   epilogue, beside the quantization of its input, which a SwiGLU's gate and up
   share and which a prompt's GDN gate does itself, in place of its bf16 rows,
   where nothing else reads those (`LinearPlan::int8Input`,
   `prefill_gdn_gate_codes`). (The segments of a format in one int8 dispatch took the 27B's and
   35B's fused inputs 20-43% less time at 65-128 rows on a 32-core M5 Max, and
   the 27B's GDN in-projection 0.6-1.0% more at 2048; on a 12-core M6 that
   in-projection 6-9% less at 65-128 rows and the same within noise at
   512-2048.)
2. *Projection, decode tiles.* A plan of up to 64 rows, a decode step's or a
   prompt chunk's, and of more on the tiles of rule 1, has its rows in table
   tiles of 8 (the last padded, `tableTiles`). Apple9's staged tile holds up to
   64 rows, whole 8 of them, as it computes 8 rows as fast a row as 16, and a plan
   of more the row groups of 24 to 64 rows that compute the fewest, in one
   dispatch (`ops::stagedRowGroups`: three of 24 at 65-72, two of 40 to 56 up to
   112, three of 40 up to 120, two of 64 up to 128, and three or four of 40 to 56
   up to 192), each group with its own split partials, so a row is the bits of its
   row on any staged height at the plan's split and, unsplit, of the prefill
   tile. A simdgroup's registers hold the
   sums and operands of 40 rows by 32 columns; two simdgroups share those of a
   higher tile (`gguf_fragment_simdgroups`), each staging every other step for
   both. Its threadgroups hold 32 columns, as those of more only wait for each
   other.
   A projection of several segments runs them in one dispatch. On Apple10 and Apple11 the matrix
   tile takes its plans in row groups of 32 rows, of 16 up
   to 16 rows (`ops::matrixRowGroups`), which walk beside each column tile and
   read its weights from memory once for all of them, or past half as many groups
   as the GPU has cores once for every four, and on Apple11 from 8192 inputs, at
   rows whose last group runs one fragment, once for every two
   (`ops::matrixWalkGroups`). A plan
   costs the 16-row fragments its rows fill. It splits
   K (`MatrixLaw`) where one row group keeps too few bytes in flight for the
   GPU's memory, or several hold fewer than 1.5 threadgroups a core. A row's sums
   do not depend on its step's rows on either tile, but the two accumulate in
   different orders, so a lane's projections change bits where its step
   crosses from one to the other, and from the column tile's two rows to three.
   The register tile holds up to its four table tiles
   (`kMaximumRegisterRows`, 32 rows), and a plan past it runs the staged tile.
   A plan of at most `GGUF_COLUMN_ROWS` (2) rows runs the column
   tile on every device (`kernels/decode/linear_gguf_column.metal`): each lane
   one column of a GEMV in registers over those rows alone (the MoE expert
   tiles' column tile, `kernels/common/gguf_column_tile.h`), eight simdgroups
   of a threadgroup splitting K and adding their parts in order, a gate/up
   pair of one format in one pass, a fused projection's segments in one
   dispatch, each column as its own tensor's; on the M5 Max a [2048 x 6144] af4g64
   projection at one row takes 18.4 us on the column tile and 28 us on the
   staged tile. It also splits K across threadgroups (`columnSplits`, the last
   partition to arrive adding the partials) only where its grid leaves cores
   short: while its threadgroups times their bits per weight hold fewer than 4.5
   a core, into partitions of at least 512 inputs, so no projection of
   Inkling-2-Mini splits on 10 to 32 cores, and Qwen3.8-Flash-Next's 320-column
   hyper-connection projections in 4-bit formats do. At one threadgroup a core
   the 16-core M5 Pro gains from a split and the 32-core M5 Max does not (a Pro
   core streams 17.6 GB/s, a Max core 13.3), so the bound stays below both.
   Other plans of Apple9 run the register tile where it takes every quantized
   segment and their formats gain on it (`ops::registerTiles`:
   IQ3_XXS, the IQ2 formats and IQ1 alone do not, and with Q2_K among them only
   a plan of one table tile), split by `kRegisterSplits`. Otherwise the staged
   tile runs at the fewest of its rows that hold the plan's, split by
   `kStagedSplits`.
   With int8 activations on, a unit whose quantized segments are all rotated in
   a format the int8 decode tiles take (`UnitFormats::decodeInt8Takes`: PQ2_0)
   runs those on Apple10 (`ProjectionCalibration::decodeInt8`), in decode from 3
   rows, whatever lanes share the step, and in a prefill chunk of 3 to 64. They
   are 16 or 32 rows high, and a plan of more runs row groups of them in one
   dispatch (`ops::int8RowGroups`: 32 rows each, 16 at 48 rows, whole 32-row
   groups stored past 64 rows). They split K in whole PQ2_0 blocks where the
   grid has fewer than six column tiles a core (`kDecodeInt8Splits`), and a
   gate/up pair of up to 16 rows (`kMaximumPairRows`) shares a pass.
3. *Float projection.* The accelerator tile runs where the device has one,
   from `minimumRows` rows and a grid of its tiles of at least half the class's
   half tiles per core for BF16 values, F32 values or a quantized format's rows.
4. *MoE.* On Apple10 and Apple11 the experts of every step, a prefill chunk's
   as a decode step's, run the matrix tile (`MoeConfig::matrixTile`) on bf16
   rows, which it reads in place, in steps of up to
   `ops::MoeCalibration::matrixChainedRows` rows (256; of experts in the grid
   lookup formats `gridChainedRows`, 16 on Apple10 and 8 on Apple11) with the
   gate/up and the down pass in one dispatch (`MoeConfig::chainedPasses`) in a
   block that takes no loads (`BlockMoeWeights::loads`). On Apple9, and on
   every GPU in a target of oQh experts, they run the staged tile: 8-row tiles
   (oQh experts 16-row ones) while a step's routes average at most one row per
   expert (up to 32 rows on Qwen3.6-35B-A3B, 8 of 256 experts a row, and 16 on
   Inkling-2-Mini, 8 of 128) and 32-row tiles beyond.
   There a GGUF block's step of at most 8 rows reads them in place
   (`ops::MoePlan::narrow`), and Apple9's decode steps chain their passes too,
   on 8-row tiles up to 32 rows and on 32-row ones up to 64; a target of oQh
   experts gathers every step's rows and runs its passes apart. A prefill chunk
   keeps 32-row tiles however many routes an expert it has: 64-row ones, which
   dequantize an expert's weights once for up to 64 of its rows, took 1-11%
   longer at 2,048 rows of the 35B's shape on a 20-core M5 Pro, the one GPU
   that ran them, in oQh codes and in GGUF formats alike. A routing of one
   shared slice, which every target of oQh experts has, is the only one with
   16-row passes (`ops::MoePlan` refuses
   others). A row's
   result is the same bits on every tile but in the grid lookup formats
   (IQ3_XXS, IQ2 and IQ1): a lane of the matrix tile reads one of a group's
   eight-element entries whole, where a chunk is half of two, and so sums the
   group's products in another order than the staged tile
   (`kernels/common/quant_entries.h`). One plan per step
   serves every block, so its router follows rule 3 in the format of most
   blocks' routers (`ops::moeRouterFormat`). From 2.5 MiB of rows a float
   projection's grid (the router's, GDN alpha/beta's, the QSA indexer's) lies
   with its row tiles on x on an Apple9 GPU of up to ten cores
   (`ops::selectFloatPlan`): a 10-core M4 takes a grid four threadgroups across
   x and then down all of y, so with the column tiles there it read the whole
   step again for each four of them (the 35B's BF16 router at 2,048 rows
   1.91 ms, 0.70 so). Every tile's grouped rows are
   the step's routes', packed (`ops::MoeScratch`). With int8 activations
   on, a prefill chunk whose dense projections run the
   [int8-activation tile](#int8-activation-prefill) runs its experts on int8
   passes too, resident or streamed, block by block and pass by pass as
   their formats allow (`ops::moeInt8GateUp`, `ops::moeInt8Down`), once its
   routes average six or more an expert of af4g64 and af5g64 throughout and 24
   of others (`ops::moeInt8Routes`, `MoeConfig::int8Passes`): from 192 and 768
   rows on 8 of 256 experts, 308 and 1,229 on Qwen3.8-Flash-Next's 10 of 512.
   Smaller chunks, every decode step (rule 1) and a target with oQh experts in
   any block, whose plans run no matrix tile, keep bf16 activations.
5. *Attention.* The kernels follow how a layout reads its pages
   (`kv::Layout::reads`, below). On Apple10 and Apple11 a prompt chunk runs in
   parts, over every page of its history of 32 fused rows and through block
   lists of the rows of a list, each in the history splits whose modeled time is
   least on the device (`AttentionPlanning.hpp` `chunkSplits`, of a part's costs
   there: `AttentionCalibration::chunkPart`, a page's, and `chunkListPart`, a step
   of a list's). These GPUs keep two of its threadgroups a core resident, and
   three of a list's, so a chunk of fewer parts, all its sequences' counted, takes
   the splits that fill them, and one of more reads each history in one split, or
   in the few that round its last wave. A dense decode step's lanes run there in
   parts of 32 fused rows too, from `AttentionCalibration::lanePartPages` pages a
   core that all their parts read (512: one lane of 16 rows of Muse Glimmer's
   after 32,768 tokens on 32 cores, four after 8,192), where a KV head has eight
   or sixteen query heads (`SPLASH_ATTENTION_LANE_GEOMETRIES`; the 27B's six leave
   a part short). A list of splits holds 512 places, 128 splits of sixteen heads'
   four parts a tile, so lanes whose first splits take over three quarters of them
   (49 of 16 rows) stay in tiles beside a history over four times their mean: Muse
   Glimmer's 64 after 512 tokens, one of them after 32,768, take 0.76 ms a layer so
   on 32 cores, 1.55 in parts. Below the 512 pages a tile's fewer threadgroups read
   the K/V, which a cycle's weights put out of the caches, fewer times. Every other
   sequence runs in tiles of 8 rows, a dense decode step's lanes, in either, in the
   splits the device picks them (below). One of a
   single tile takes one history split per 16 pages its rows
   read, between 32 and 128; each tile of a longer one, one per 32 pages its
   rows read, at least 32 shared out over the
   sequence's tiles and at most 32, nor 256 over its tiles
   (`AttentionPlanning.hpp` `attentionSplits`): as many as a tile alone takes
   made sequences of two to four tiles slower. A sparse sequence of a single
   tile takes at most the splits that the blocks its rows may select fill, and a
   longer one, which reads its lists' blocks, the shared splits; a verify step's
   sparse lanes together fill at most four threadgroups a core
   (`AttentionCalibration::sparseVerifyThreadgroupsPerCore`), so their partition
   follows the step's lanes. A long history is the exception to a dense chunk's
   one split (`chunkRuns`): from two passes of
   `AttentionCalibration::chunkPassBytes` of a KV head's keys and values on (4
   MiB each), a sequence whose own parts fill the resident threadgroups one and
   a half times (two a core, four of heads of 128 dimensions, Flint's) takes at
   least a split a pass, and one whose parts fill them four times reads it pass
   by pass, in one split ([GGUF tiles](#gguf-tiles)). A prompt chunk's sequences
   in tiles attend as each does alone, whatever its batch, but for sparse ones of
   at most two tiles each, which share four threadgroups a core as a verify
   step's lanes do. The dense lanes of a
   decode step, one or several, share the device's cores, and the draft's
   selector gives each its rows on the device,
   of which the host knows the cap alone: a lane of 5 rows at a cap of 16 leaves
   its second tile empty. So the device picks their splits, once a step for
   every layer of one plan (a windowed target's two kinds twice;
   `ops::PagedAttention::addStepSplits`,
   `kernels/shared/attention_splits.metal`): as many pages a split for every
   lane, those of the least modeled time over the tiles that hold rows, or the
   parts of them that do where a tile runs in several (`ops::DecodeTileCosts`, or
   `AttentionCalibration::chunkPart` of lanes in a chunk's parts),
   which fill the threadgroups the GPU keeps resident, three of a tile's a core on
   Apple10 and Apple11, once or a few whole times and leave no last wave of a
   few. A lane so sums its rows in a partition that follows its step's lanes.
   A dense split runs a list of splits and no others (`SplashAttentionSplits`),
   the device's, whose grid it writes too, or a host's where it knows the rows
   (`ops::listSplits`), so that a short history, or a tile of no rows, leaves
   no threadgroup idle beside the others. Against each lane's own splits a
   layer's attention takes 34% less time on a 32-core M5 Max, 32% on a 12-core
   M6 and 15% on a 10-core M4 over 164 steps of 2 to 64 lanes that fill their
   tiles after 1,024 to 32,768 tokens, of one history and of their own, and 32%
   on a 16-core M5 Pro over 84; and over 28 steps of 2 to 24 lanes of 1 to 16
   rows at a cap of 16, after 2,048 and 16,384 tokens, 22%, 24%, 8% and 14%,
   none of them longer. The list takes the GPU 11 to 33 us a step of 2 to 24
   lanes. With int8 activations on, over INT8 pages a dense split scores INT8
   queries (`q8q`; bf16 ones where projections round in every step, Muse Glimmer's)
   from `AttentionCalibration::int8QueriesFromPages` pages a
   split of the command's longest tile would read at the splits
   `attentionSplits` gives it, a chunk's parts too (8 on Apple10; never on
   Apple9, whose matrix operations share the FP32 pipe); a command's sequences
   share the choice.

   Relative attention (`ops::RelativeAttention`, Inkling-2-Mini's) runs a KV
   head's fused rows, a row each of its three query heads', in parts of up to 32
   on every GPU; a decode lane of up to ten rows is one part. Chunks and decode
   steps alike take the splits of a dense chunk's parts (`chunkSplits`), 32 at
   most, by costs of its own (`AttentionCalibration::relativePart`), so that a
   lane's follow its step's lanes, and on Apple10 and Apple11 a chunk its passes
   too (`chunkRuns`). With int8 activations on it scores INT8 queries where a
   split so taken reads `int8QueriesFromPages` pages. The last split of a part to
   finish combines them, with no reduce after it. A lane of one part stores its
   K/V as it attends; a longer lane's and a chunk's are stored by a dispatch
   before (`RelativeAttention::addStore`).

6. *GDN.* A prompt's scan runs in blocks ([Kernels](#kernels)) over each run of
   a chunk's rows, up to a state captured inside them or their end, of a row a
   core or more, and at least 32 (`ExecutionPlans::gdnPrefill`): on the neural
   accelerators of Apple10 and Apple11, on the ALUs of Apple9. A few blocks take
   about as long on every GPU, the scan by tokens a time its cores share. A
   simdgroup lasts the run, so two halve a state on the accelerators where the
   value heads' waves over the cores then end sooner. A decode step's
   threadgroups, a value head of a lane each, take eight simdgroups, and on
   Apple10 and Apple11 sixteen where they are no more than the cores
   (`ops::GDN::decodeSimdgroups`).

`kernel-selection`
(`dev/tests/engine/kernel_selection_test.cc`) pins every plan of every
family's projections (a rotated PQ2_0 unit's with its int8 activations), float
tiles, MoE blocks and attention, and the rows its GDN scans take in blocks, on
nineteen device classes and core counts, with int8 activations on, as a golden
of one FNV-1a-64 per device, section and group, and `--dump <dir>` writes the
plan lines; a change of a rule or an entry shows as the groups it changes.
Kernels and their instances do not depend on any of this.

### Warmup and pipelines

Metal creates a kernel's pipeline, one for each set of its function constants
(a fused projection's formats), the first time a dispatch names it, while the
thread that submits the command, which is the serving loop's, waits: a request
whose command names a kernel no earlier command did waits while its pipeline
is created, and so does every status request behind it. With a warm shader
cache that is a load of milliseconds; cold, after an install or a macOS
update, it is a compile, and the 27B's first 17-row chunk waited 19 s for its
kernels, created one at a time, on an M5 Max planned as a 16-core Apple9 GPU.
Metal compiles side by side, so the backend creates a command's new pipelines
together, at most 4 at once, each compilation holding memory of its own
(`MetalBackend::Impl::kPipelinesCreatedAtOnce`): the 27B's cold start took 49 s
on an M5 Max, against 129 s one at a time.
So before Ready the start creates the pipelines of every command serving runs,
through every projection, and runs only one of each kind
(`ServingRuntime::requireWarmup`):

- a prefill of a chunk of the most rows, 2048, of which only the first pass of
  as many as the target has attention layers runs (every layer where the Neural
  Engine split's set-up needs their time), and, without
  running it (`model::PrefillWarmup`), one of two chunks where a group's
  experts join and one of each class of chunk whose
  projections or attention run kernels of their own, of its fewest rows
  (`ExecutionPlans::prefillRowClasses`): each decode tile and height a chunk
  takes, from 1 (the column tile), 3, 9, 17, 33 and 49 rows (on Apple9 each
  count of rows its tiles store, up to 192), and the prefill tile, from
  65 rows (on Apple9 193; on Apple10 and Apple11 a projection leaves the matrix
  tile for it at rows of its own, rule 1, so a chunk of 33 rows and the one of
  the most run both its kernels); a hyper-connected target's mix norms in
  threadgroups of two rows a stream (`ops::HyperConnection::normGroupRows`),
  from the rows that outnumber the GPU's cores (13 rows on 12 cores; 17 on 16
  and 33 on 32, where a decode tile's class starts too); a MoE target's
  expert passes
  (`ops::selectMoe`) where no class before them and no chunk of the most rows
  runs their pipelines: on Apple9 none, as its 8-row passes start with the
  first class and its 32-row passes are the chunk of the most rows', on
  Apple10 and Apple11 the matrix tile's, chained from 1 row and apart from 257
  (grid lookups' from 17 on Apple10 and 9 on Apple11, where a decode tile's
  class starts too), and, where the
  chunk of the most rows runs the int8 passes, a bf16 down pass of several
  column tiles a threadgroup (`MoeConfig::downColumnTiles`) that shorter chunks
  run (Qwen3.8-Flash-Next's in MLX's 4 or 5 bits from 257 rows on 10 and 12
  cores, where its passes stop chaining, and 300 on 16, up to the int8 passes'
  308); the int8 passes are the chunk of the most rows'.
  These are required as the first is. Every other kernel choice a
  chunk's rows make has one threshold (the float tiles, the MoE router's
  tile, the staged norm, the GDN scan in blocks, each of the two kernels of a
  call of Inkling-2-Mini's message gates (`ops::MessageGate::plan`), its
  relative attention over bf16 or INT8 queries (`ops::RelativeAttention::plan`),
  and the Neural Engine split, which takes no class's first chunk), so the chunks of
  one row and of the most take both
  sides. `kernel-selection` checks that
  every projection, float and MoE tile and GDN scan a chunk of 1 to 2048 rows
  selects on its nineteen devices, and the kernels its prefill attention runs after each
  history it plans, are these chunks', and that no class's chunk repeats the
  most rows'. Each prefill also creates its chunk's
  kernels after the longest history the target serves, the
  draft rebuild a restored lane's first chunk begins with, which no other
  command runs, so a memory-limited restore warmup leaves none of its kernels
  to serving, and what a state captured inside a chunk runs, which no warmup
  captures (Flash-Next's PLE history, `QwenTarget::addInsideCapture`);
- a decode of one lane, one of each other width whose step costs the start has
  yet to measure where the memory plan holds it beside the state a restore
  caches, and that restore where the plan holds a lane beside its state (it
  takes a lane the decodes left idle), all beside what the start holds from
  its outset, the KV runway and a spilling target's Index runway and readers'
  tables (`EngineMemoryPlan::warmup`). A width's pipelines are those of every
  step up to the most rows a cycle takes: sixteen a lane and 512 in all, where
  experts stream the rounds of 32 its cost line ends at, and under
  `--verify-rows all` eight rows a lane (`decode-profile --serving-check
  on` runs them all). Each decode also creates, without
  running it, its verify after the longest history the target serves: each
  choice a verify's history makes but one has one threshold, whose other side
  the decodes' short history does not take, INT8 queries past 7.2K tokens at up to
  eight rows a lane and 3.6K at sixteen on Apple10 and Apple11, and the Qwen4
  families' sparse attention past 2,048 (its indexer's
  scoring and selection, and the attention's block lists, which a prefill
  past 2,048 tokens runs too). A dense step's split kernels change twice, with
  the queries and from tiles to a chunk's parts: it creates those between too;

and it prepares the sampling kernels' dispatches without running them
(`MetalBackend::preparePipelines`). The start measures the step costs of each
width up to eight, then of 16, 32 and its own lanes
(`ExecutionLimits::measuredLanes`), unless an earlier start kept them or its
experts stream; each width that runs no decode creates its cycles'
pipelines without a step (`warmup.prepared_steps` in `/status`), as does one
that memory keeps from running (`warmup.memory_limited_steps`). Each prefill of a
model with vision creates the kernels an image encodes with
(`ops::ImageEncoder::preparePipelines`). What no warmup creates stays cold, as
the kernels of KV on the SSD.
From Ready on the backend counts each pipeline it creates
(`metal.pipelines_created_while_serving`) and logs it once, with its name, its
function constants and how long it took: as a warning where that was 100 ms or
more, a wait its request notices, as a cold pipeline of every GGUF format's
seconds were.

The start counts its warm-up in steps: the prefill of the most
rows, each row class's, each decode width a batch may take, the state restore
and the Neural Engine split's set-up where there is one. The step of a width
that runs no decode ends at once, and its kernels are created after the others'.
Warming says how many of all have ended, as the warm-up begins and as each
step ends ([Native protocol](#native-protocol)); the server prints each
(`Warming up · 3 of 11 steps`) and writes it to its serve record, from which
the app shows the start's progress and why it can take long. The steps do not
count time; the first start after an update, which creates every
pipeline, spent 56 s before Ready for the 27B and 145 s for Flint on a 48 GB
M5 Pro, where later starts take about 14 s.

### GGUF tiles

A GGUF projection runs on one of the tiles of `LinearTile` (`runtime/ops/Linear.hpp`), a prompt
chunk's rows as a decode step's, by the device's calibration row ([kernel
selection](#kernel-selection), rules 1 and 2). One or two rows run the column tile on every GPU, but
for a gate/up pair in two formats. Past them Apple10 (M5) and Apple11 (M6) run the matrix tile and
the prefill tile, and Apple9 (M3, M4) the register tile up to 32 rows, the staged tile up to 192 and
the prefill tile past them. On Apple10 the staged tile's int8 forms take rotated PQ2_0 units
(Ternary-Bonsai's).

The matrix tile (`LinearTile::GgufMatrix`, `kernels/decode/linear_gguf_matrix.metal`,
`kernels/common/gguf_matrix_tile.h`) multiplies without a stage or a barrier in its walk of K. A
threadgroup computes 32 columns of one K partition with eight simdgroups, each taking every eighth
group of 32 inputs. Each lane decodes into registers the weights of the four columns its elements of
the right operand hold, MPP reads the rows from memory, and `matmul2d` multiplies 16 rows by 32
columns by 16 inputs. After K the simdgroups' sums add in their order, so a row's sums depend on its
K partitions alone. A plan costs the 16-row fragments its rows fill: one up to 16 rows (`_m16`), two
up to 32 (`_m32`), and row groups of two past them (`_w32`). On Apple10 GPUs of fewer than 32 cores a
decode step's plain, unsplit Q4_K projection of 4096 inputs or more runs 33 to 48 rows as one group of
three (`_m48`) from six column tiles a core (`q4kWideFromTiles`). A gate/up pair runs in two passes.
The tile is written for the operand layout of Apple10's and Apple11's `matmul2d`, and `Linear` refuses
a plan of it on Apple9.

A vocabulary head of 8-bit integer codes (Q8_0, MLX affine, zero point) loads in split planes where
decode steps run the matrix tile (`gguf::splitHead`, `GGUF_FMT_SPLIT`): the leading 5 bits of every
code, then the last 3, in the bytes the whole codes take. Past one row group (32 rows) they take
longer to read than whole ones, so a start of more lanes than usually fill one, at about four rows a
lane, keeps the head whole: past 8 lanes, or past 4 under `--verify-rows all`, whose steps hold 8
rows a lane. The persistent cache serves both. A split head runs the tiles of whole planes, but the
matrix tile at one and two rows too. A decode step of up to 32 rows whose lanes all select among at
most `GGUF_RANKED_TOKENS` greatest logits, greedily or by top-k, with no mask and no penalty
(`Sampling::ranks`), reads the leading bits first (`Linear::addRankedHead`). A logit differs from
its leading bits' sum by at most the norm of what the last bits add to its weights
(`gguf_split_norms`, written with the image) times the norm of the input row (Cauchy-Schwarz; the
norms also hold the sums' rounding). A threadgroup whose logits could so reach a row's floor, the
least of the greatest logits of as many column tiles as the selection reads ranks, reads its whole
codes and raises the floor. Which tiles do depends on the order they run in. The last floor does
not: every logit at or above it is the matrix tile's sum of the whole codes, bit for bit, and the
sampler counts none below it. Other steps, a head with a LoRA update and a prompt's first token read
the whole codes. The draft reads the leading bits alone (`Projection::leadingBits`), each code as
the middle of the eight that share them: its proposals move a little, and the target selects as
before.

The register tile (`LinearTile::GgufRegister`) runs the kernels of
`runtime/metal/kernels/decode/linear_gguf_sgmatrix.metal`, which feed the codes themselves to bf16
matrix operations, each chain of 32 inputs (16 for 16-input scales) closed by its fp32 scale, so
every output is the bf16 rounding of its fp32-accumulated sum. The coefficient group is the inputs
one scale covers (a format's `Group`: 16, 32, or the groups of a meta unit that share one, as MLX
affine's groups of 64 and 128, PQ2_0, Q2_0, FP8 and BF16 do): a simdgroup decodes a column's
coefficients into threadgroup memory once per group, and a format with a min adds its term, the min
times the sum of those inputs, once per group but at least once per 64-input span of the table, from
that span's sums (a group of 128 gathering four sums across two spans took 4.5-8.8% more time at
four lanes than a term per span). The MMA shares Apple9's FP32 pipe with that epilogue; on a 10-core
M4, against a decode and min term per 32 inputs, MLX 4-bit g64 at the 19 projection shapes of the
27B and 35B and their drafts takes up to 2.7% less time per shape at one lane (none on the 35B's GDN
in-projection, most on the LM heads and the 35B draft's down projection), 1.7-3.7% at two and three
and 3.3-4.6% at four, which over a B1 DFlash2 cycle's calls of those shapes is 16.67 instead of
16.89 ms on the 35B and 165.80 instead of 168.06 ms on the 27B; MLX g128 takes 1.7-1.9% less in
total at one to three lanes and 3.6% at four, though not 4-bit 2048 x 4096 at one to three. A chain
over a whole 64-input group instead leaves a lane two dependent chains per simdgroup where it has
four, and took 1-6% more time at one to three lanes. A zero point is such a term too, entered where
it costs no epilogue: codes with one enter as 160 + code - zero, and the term's last chain starts
from -160 times the sum of its inputs, from the table's sums of 32 once per group and span where a
scale covers 32 inputs or more (Q4_0, Q5_0, IQ1_S, PQ2_0, Q2_0), and from the table's seed of 16
inputs per chain where scales cover 16 (Q6_K, Q3_K, IQ1_M). On the 10-core M4, against a decode and
a seeded chain per 16 inputs, those five formats at projection shapes of 2048 to 17408 columns take
1.4-7.1% less time at one lane and 3.5-8.0% at two to four. The zero point as an epilogue term
instead, b * sum with b = -(128 + zero) s, took up to 3.3 points more (IQ1_S at one lane, 2.0-2.7 in
Q4_0 and Q5_0 at two to four), and so did chains of 32 seeded with the sum of two 16-input seeds;
code - zero as the operand, its chains starting from zero, took 2.0-5.9% less time than seeded
chains at three and four lanes in Q6_K, Q3_K and IQ1_M but up to 3.5% more at one and two (Q3_K at
one lane). They read their activations as the Table16 table (`kernels/common/gguf_sgmatrix.h`) that
the input's producer writes, or `decode_linear_gguf_prepare` when none did. The formats whose
operands those kernels build from grid lookups, IQ3_XXS, the IQ2 formats and IQ1
(`ops::gridLookup`), decode faster on the staged tile there, which takes a projection all of
whose segments are in them, and past eight rows one with Q2_K among them. F16, whose 11-bit
significands bf16 does not hold, has no register kernels (`quant_register_format`), and they read a
tensor in rows of whole coefficient units (`quant_register_tensor`: 256 inputs for a format of
several groups per meta unit, else 64), each K partition whole units (`quant_register_unit`): a
projection with a segment they do not take, or a gate/up pair with one, stages at every lane count,
and its decode storage holds the staged tile's rows. Partitions of under 512 inputs at sixteen
splits (one or two coefficient units) take 2-10% more time at one to three lanes, which the tiers
never pick, as sixteen keep 512 inputs per partition; at eight, partitions of one unit took 4.1%
less to 0.8% more.

The staged tile (`LinearTile::GgufStaged`) runs the kernels of
`runtime/metal/kernels/shared/gguf_linear.metal`, which dequantize each weight once to half in
threadgroup memory (`kernels/common/gguf_staged.h`). A step's weights, and its meta unit when it
enters a new one, load while the products of the step before run: their DRAM round trips overlap
those. Apple9 runs it where the register tile does not take a plan, in heights of whole 8 rows up to
64 and in row groups past them. It has no unit for `matmul2d`, so the tile multiplies 8 x 8
`simdgroup_matrix` fragments (`gguf_fragment_steps`), of whatever rows its pipeline's constant names,
to the bits that the prefill tile's `matmul2d` has there.
A rotated PQ2_0 gate/up pair decodes in one int8 dispatch of up to 16 rows
(`LinearConfig::oneGateUpPass`), each simdgroup staging both tensors' columns; its output is bitwise
the two passes' at the same K split.

A prompt chunk runs the plans of its rows like any other command, or past 64 rows on Apple10 and
Apple11 the [int8-activation tile](#int8-activation-prefill) where it takes the weights. The
segments of a fused projection that take no epilogue and write bf16 run in one dispatch, as a
dispatch costs about 0.045 ms however narrow, but on the prefill tile of Apple9 or where one of
them shares its stage, which run one a format. A projection of tensors side by side
(`Projection::sideBySide`: two or three projections of one input, each one tensor of one shape and
format) takes the plan one of them takes alone, over all their columns
(`ProjectionShape::planOutputs`, which the arena bound and the storage rows also follow): every tile
runs a fused projection's segments at one configuration each as its own projection would
(gguf-projection), so each tensor's columns are the bits of its own plan, in one dispatch where the
tile fuses them.

A split tile's partials are added by the last partition to arrive at the tile's counter
(`kernels/common/split_reduce.h`, which every split kernel shares): every thread fences its stores
at device scope before its threadgroup arrives, and every thread of the last one fences again before
it reads, since a barrier orders memory for its own threadgroup alone. The threads then share the
tile's sums evenly, up to four columns a load (`split_add`), and the loads of two partitions are in
flight at once (`split_sums`).

The register and the staged tile split by tiers (`TierLaw`: column tiles per core, inputs per
partition and partitions, measured on a 40-core M3 Max), the staged tile by the register tile's of
eight partitions, each of whole pairs of its 32-input steps (`ops::stagedTakesSplits`), and the int8
decode tiles by one of their own (`kDecodeInt8Splits`). Past 56 rows Apple9's staged tile splits as a
grid of as many times its columns as it has row groups, one of 64 rows counting as two of 32.
Partitions stop at eight, but the register tile splits a grid that
eight leave below three threadgroups per core into sixteen while partitions keep 512 inputs
(Qwen3.8-Flash-Next's hyper-connection down projection, 320 columns over 10240 inputs; by width on
the 10-core M4, eight instead took up to 21% more). The tile and the split follow the step's rows on
every GPU, and each sums in its own order, so a request's greedy output may change with the requests
batched with it, and with it a step's time.

#### Experts

The MoE experts (`runtime/ops/MoE.cpp`, `kernels/shared/moe_gguf.metal`) run on the staged tile over
the grouped rows or on the matrix tile, which reads the step's rows in place (below). A
block routes as one of the routings the kernels compile
(`ops::kCompiledMoeRoutings`): its router weights a row's top k experts by the softmax of their
scores (`MoeRouter::Softmax`, the Qwen families) or by each one's sigmoid over the sum of theirs
(`SigmoidNormalized`, Flint and Inkling-2-Mini, whose router picks them by score plus a bias per
expert and whose SwiGLU is softcapped at 4 and 25), and every row also visits the
`MoeShape::sharedSlices` slices, none on Inkling-2-Mini, of the
shared expert, ids `experts` on, of the routed experts' width, each weighted by the sigmoid of the
block's scalar gate (`sharedGate`) or by 1. A shared expert wider than the routed ones runs as such
slices in the grouped passes: the planner keeps its gate and up rows and lays its down projection
out as column windows (`gguf::TensorRows::windows`), so slice s's rows of each projection follow
slice s - 1's (`moe_gguf_segment`).

The select kernel names the routing's select suffix (`moe_route_select_f32_sigmoid_s2`), the
grouping, for a prompt's many routes one threadgroup of `MOE_GROUP_THREADS` threads, and the expert
passes its slices suffix (`moe_group_routes_s2`, `moe_expert_gguf_m8_down_s2`); the softmax
router's one gated slice is the unsuffixed instances.

The grouping packs the tiles' rows, a grouped row per route, each tile's after the tile before it's
(`MoeTileDescriptor::first_row`): a tile's 8-, 16- or 32-row matmul reads past its live rows into
the next tile's, or past the last tile into the `tileRows - 1` rows the scratch holds past the
routes', and stores its live rows alone. The gather copies each grouped row's input there for the
gate/up pass, but not for a step on the matrix tile (below), whose lanes load their rows through
the routes, nor for a narrow one on Apple9, of at most `MOE_NARROW_ROWS` rows
(`ops::MoePlan::narrow`; 8, as Apple9 multiplies on the FP32 pipe that dequantizes: Qwen3.6-35B-A3B
UD-Q4_K_M's 16-row step gathered onto 8-row tiles took 19.18 ms against 20.10 in place on an
80-core M3 Ultra): its gate/up pass reads the step's rows in place, a column tile each route's row
through the grouped routes, a staged tile all of the step's rows in one 8-row matmul
(`MoePlan::inputRows`), whose routes' rows it stores; a row's sums are the same bits on every
tile's matmul, so a narrow step runs no gather: one dependent dispatch and the copy of its routed
rows fewer an application. Merging the selection into the grouping's dispatch instead did not pay:
a dependent dispatch costs about 1.4 µs in a command, less than the merged kernel's added work.

On the matrix tile (`MoeConfig::matrixTile`, `moe_expert_gguf_matrix_*`; Apple10 and Apple11, every
step's bf16 passes but for a target of oQh experts) a gate and an up simdgroup, or two
of the down pass, each walk all of K for 32 columns of an expert tile in 16-row fragments, one or
two, in the dense matrix tile's matmuls, the weights decoded into registers
(`kernels/common/moe_matrix_tile.h`). Four lanes share each column's group of 32 inputs, and the
decode keeps them from each doing all of its work. Where a super-block's header packs the scales of
its eight groups (Q4_K, Q5_K, Q3_K, Q2_K, NVFP4), each lane parses one column's and leaves
them for the four in threadgroup memory, 2 KB a simdgroup. In the grid lookup formats each lane
takes one whole entry of eight elements (`kernels/common/quant_entries.h`) and the eight inputs
beside it, where a chunk is half of two entries, which two lanes would look up alike; a group's
products then sum in another order. The other formats' sums are the staged tile's, bit for bit
(gguf-moe, in every format and, in Q4_K, at every count of live rows). The lanes load their rows
into the left operand themselves, each row through its route, so the pass reads the chunk's rows in
place (`MoePlan::readsInPlace`): no gather, and the grouped input holds the router's scores alone, 2
MB of scratch rather than 75 at the 35B's 2,048 rows. MPP's own read of gathered rows took the
gate/up pass 11-24% more at 512 and 2,048 rows on the 32-core M5 Max.

Up to `MoeCalibration::matrixChainedRows` rows (the grid lookup formats' `gridChainedRows`) both
passes of a block that takes no loads (`BlockMoeWeights::loads`) run in one dispatch
(`moe_expert_gguf_matrix_chained`), the down pass's threadgroups beside the gate/up pass's last
ones: each waits for its tile's gate/up threadgroups through counters in the tile count for a
bounded number of loads and else leaves its column tile to the last of them. What one threadgroup
hands another inside a dispatch, the intermediate, is written and read through `coherent(device)`
pointers alone: on a GPU of two dies a plain one reads stale values. Past those rows they run
apart, and, as a down threadgroup's walk of K, the intermediate size, is short against its start,
on a wide grid (`MoeCalibration::wideDownFromThreadgroups`) each runs four column tiles in turn, of
intermediate sizes up to 1,024 (`MoeConfig::downColumnTiles`; the grouping writes the narrower
grid). On such a grid a prompt's combine, which the memory bounds, as every routed output comes
from a place of its own, also runs the shared slices' down product, which reads little
(`moe_combine_shared`, bitwise the two passes); the down pass's grid then ends before their tiles
(`MoeGroupParams::shared_apart`). Not where the down pass reads int8 rows or an adapter replaces
the shared expert's output.

The expert passes launch the live tiles alone: the grouping kernel writes each
pass's grid with the tile count, and the pass reads it as an indirect dispatch
(`ComputeDispatch::indirectThreadgroups`). They find a routed expert through the block's slot table
and the chunks that hold its slots (`ops::ExpertChunks`): slot s below floor_slots is at place s of
the floor chunk, chunk 0, and slot s from floor_slots on at place e - (c - 1) * chunk_slots of
elastic chunk c = 1 + e / chunk_slots, where e = s - floor_slots (a branch uniform per threadgroup).
The passes reach the chunks' regions through a table of `MOE_EXPERT_CHUNK_ADDRESSES` GPU addresses
per chunk (`MoE.h`, `moe_expert_chunk`, [Residency](#residency-and-kv-extents)); a resident block's
experts are one chunk of its routed planes, floor_slots = chunk_slots = its slots, a streamed
block's the expert store's floor and elastic chunks of its size (`model/ExpertChunkLayout.hpp`,
[Streamed experts](server.md#streamed-experts)).

The staged tile runs gate and up in one pass, a gate and an up simdgroup on the same columns,
bitwise the two passes' intermediate; the simdgroups share one pair table where gate and up share
their routed and their shared formats. Splitting K between two pairs of simdgroups did not pay on
Apple9: a 10-core M4 took 0.95-1.06 of the time.

An expert's only tile of at most `GGUF_COLUMN_ROWS` live rows runs on the column tile
(`kernels/common/gguf_column_tile.h`) rather than the staged one, and the two sum a row's products
in different orders: a route's output depends on how many rows the step routes to its expert, so
decode results of MoE targets, the 35B's included (oQh v2 packs' on M3 and M4 alone), are not
invariant to the batch (`kernels/common/moe_expert_slab.h`). Under the default `--verify-rows auto`,
a decode step's rows also follow the step costs the start measured on the Mac, the cost of passes
over history its cycles fit (`model::StepCosts::observeContext`; a streamed-expert target's, the
cost line its cycles fit, `model::CostLine`) and the acceptance the verify budget learns from
earlier requests ([Drafts](models.md#drafts)), so decode results can differ between runs of
one request.

#### Float projections

The float router, QSA indexer (an oQh pack's on the oQh tiles, into fp32) and alpha/beta projections
run in `kernels/shared/gguf_float.metal`,
which runs two projections of one input in one dispatch where they take the same tile (the
indexer's query and key, each on the tile of its own width), and the token rows are gathered by
one template in `kernels/shared/embedding.metal`. The float projection reads a quantized format's
rows (`QuantizedSegment::rows`) through the gather's decode
(`kernels/common/gguf_embedding_formats.h`), the MLX affine formats as runs of 8 codes with their
block's scale and bias, read a step ahead and decoded once for the step's products, and writes
their products in fp32, the router's scores. The 35B's 8-bit affine router (256 x 2048, 0.56 MB
a layer against its F32 values' 2.1 MB) trades the bytes it saves for its decode: at one to four
lanes it takes 5.2, 6.3, 7.4 and 8.5 us on a 32-core M5 Max against 6.7, 7.1, 7.5 and 8.2 for its
F32 values (4% slower at four lanes), 6.3, 8.3, 10.4 and 12.6 against 14.7, 16.1, 16.5 and 17.9
on a 12-core M6, and 10.9, 14.7, 17.9 and 21.1 against 22.2, 23.9, 26.2 and 28.0 on a 10-core M4;
the 122B's (256 x 3072) 6.7, 8.4, 10.0 and 11.5 against 9.0, 9.5, 10.0 and 10.9 on the M5 Max
(`gguf-projection-benchmark float-af8g64 256 2048`, weights DRAM-cold). In the 35B's one-lane
decode on the M5 Max its dispatch takes 8.4 us a layer against 9.45 (`decode-profile`, ABBA, 4
runs of 96 cycles a build): 0.04 ms of a 14.7 ms cycle, within the cycle's noise. Prefill chunks
of 1024 to 2048 rows on the M5 Max's accelerator tile, where the decode lies on each step's
critical path, take -10% to +7% of the F32 values' time.

A float projection takes the neural accelerator tile on Apple10 from 16 rows and a grid of its
64 x 32 tiles of 1.5 per core for BF16 values, 2 for F32 values and 3 for a quantized format's rows,
by the bf16 parts the tile multiplies a weight as (one, three, three decoded; `selectFloatPlan`). It
stages three parts in threadgroup memory; BF16 values go to registers instead, for 32 rows a
simdgroup, with no barrier in the walk of K.
Where the two tiles take the same time on a 32-core M5 Max and a 12-core M6
(`gguf-projection-benchmark float-<format>`, rows in steps of 64): F32 at 2.0-2.67 tiles per core
for 256 columns of 2048 or 3072 inputs, and 1.75-2.0 (M6) or 2.0 and above (M5 Max) for the 64 and
96 of GDN alpha/beta; quantized rows at 2.67-4.0 (8-bit and 4-bit affine, Q8_0, Q4_K). Over those
points the rule's tile takes at most 13% (F32) and 6% (quantized rows) longer than the faster one,
where 1.5 for every weight took up to 42% and 61% longer; on the M5 Max the 35B's native router rows
take 52.6 us at 512 rows on the simdgroup tile against 71.8 on the accelerator's. BF16 crosses at
0.67-1.33, under its rule, which keeps a decode step's 16 to 32 rows of a 512-column router off the
accelerator tile on 12 cores (1.6-1.8x the simdgroup tile's time there). These plans are fixed
rules of GPU family, core count, shape and format.

#### Rotated projections

A rotated projection rotates its input once into `LinearScratch::rotated`
(`gguf_rotate`, in fp32 and rounded once to bf16) before its quantized segments,
whose kernels are the format's, while float segments read the input as it is;
the register tile prepares its table from the rotated rows, so the input's
producer writes plain rows. The token table gathers each row through the inverse
(`gguf_embed_rotated_pq20`).

In int8 activations (`LinearConfig::decodeInt8`, rule 2) the rotation
writes int8 rows instead (`gguf_rotate_int8`), one fp32 scale per row and
rotation block, whose values the rotation spreads evenly, and the staged plan
runs the int8 tiles, the staged tiles' dispatches on int8 stages
(`gguf_decode_int8_pq20_m<rows>`, whose pipelines take their epilogue as the
staged ones do, `_gate_up` and `gguf_decode_int8_pq20_fused_m<rows>`), at 16
or 32 rows, a plan of more in row groups of them (`ops::int8RowGroups`):
PQ2_0's two-bit codes q stand for q - 1, exact in int8, staged at a byte per
weight, and the neural accelerator multiplies int8 at twice its bf16 rate. The
projections of a layer of the 27B Bonsai take about as long there as on the bf16
tiles up to 16 rows and up to a third less past them (20-core M5 Pro, 32-core
M5 Max), but on a 12-core M6 3 to 12% longer up to 64 rows, so Apple11 keeps the
bf16 tiles.

Every int8-activation path (these rows, the [int8-activation prefill
tile](#int8-activation-prefill)'s groups and the attention tiles' INT8
queries) quantizes by one rule, `kernels/common/int8_activations.h`: a block
whose largest magnitude is m codes x as clamp(rint(x * (127 / m)), -127, 127),
ties to even, with scale m / 127, both quotients correctly rounded so that the
tests' references compute the same codes; a block whose m is 2^-100 or less
codes as zeros; and a block holding an infinity or a NaN, which its codes
alone would round to finite values, takes a NaN scale, so that its row goes
on in NaN as it would in bf16: a projection's outputs are not finite, and an
attention row's softmax statistics are NaN, which the reduce writes as zeros.

#### Kernel names

A GGUF kernel of one quantized tensor names its epilogue: `a` none, `r` residual, `g` the up pass
with the silu gate, `l` a hyper-connection mix's low step and `u` its up projection with the stream
average, with `_f32` where it writes fp32 rows. The column tile's are `gguf_column_<e>`, the matrix
tile's `gguf_matrix_<e>_<m16|m32|w32>` and `gguf_matrix_a_m48`, and the prefill tile's
`gguf_prefill_<format>_<e>`, on the shared stage `gguf_prefill_shared_<format>_<e>`. The staged decode ones are
`gguf_decode_<format>_s<simdgroups>` with the rows as a
constant (`GGUF_CONSTANT_STAGED_ROWS`), each with its split path only where a plan splits K
(`GGUF_CONSTANT_STAGED_SPLIT`), and the register ones `gguf_decode_sg_<format>_l<lanes>`, whose
pipelines take their epilogue, or the logits' fp32 rows, as a function constant
(`GGUF_CONSTANT_DECODE_EPILOGUE`), so that the library holds each tile once. Gate and up run in one pass as
`gguf_column_gate_up` and, PQ2_0's, `gguf_decode_int8_pq20_m16_gate_up`, the experts' as
`moe_expert_gguf_m<rows>_gate_up`, with their down pass `moe_expert_gguf_m<rows>_down`, and on the
matrix tile as `moe_expert_gguf_matrix_*`. The fused projections run `gguf_column_fused`,
`gguf_matrix_fused_<m16|m32|m48|w32>`, `gguf_decode_fused_s<simdgroups>` or `gguf_decode_sg_fused_l<lanes>`
by their tile, and on the prefill tile one `gguf_prefill_fused` for several formats, or one
`gguf_prefill_<format>_a` a format on Apple9 and where one of them shares its stage (on the
int8-activation tile, `gguf_prefill_int8_quantize` and one `gguf_prefill_int8_<format>_a` a format).
The column, matrix and fused pipelines decode their segments' formats alone,
and a MoE expert pass's (`moe_expert_gguf_*`) its routed and shared formats alone, which specialize
them as Metal function constants (`ComputeDispatch::constants`, a pipeline per name and values), so
that a first use compiles a
loop for each of those formats rather than for every one. The matrix tile's down pass takes the
column tiles a threadgroup runs as a constant more, so one tile and several are two pipelines. The
norm, GDN, hyper-connection and attention-reduce variants that also write the register kernels'
input table carry `table16` in their names. The epilogue kinds of every GGUF tile are in
`kernels/common/gguf_tile.h`, the
SiLU and sigmoid every kernel shares in `kernels/common/activation.h`, and the MMA helpers every
register kernel uses, GGUF or fp32, in `kernels/common/sgmatrix.h`.

#### oQh tiles

An oQh projection of up to 64 rows runs the matrix tile on every GPU (`gguf_matrix_trellis_<e>_m<rows>`),
and its experts `moe_trellis_pass_m<rows>`, both of which decode a 64-input unit of 16 columns at once for
every fragment of 16 rows (`trellis_strip_sums`). Past 64 rows a projection runs the oQh prefill
tile, unsplit (`gguf_prefill_trellis_<e>`, `kernels/prefill/gguf_prefill_trellis.metal`): tiles of
64 rows whose four simdgroups each stage two of a block's strips and multiply both 32-row halves by
them, so that a weight is decoded once for 64 rows. From 128 rows Apple11 runs the experts' 32-row
tiles on strips of 32 columns, whose lanes load the rotated rows too (`moe_trellis_pass_w32`,
`ops::MoeConfig::trellisWide`). On Apple9, whose matmul operand holds no runs of four inputs that a lane could
decode, the `s` instances stage the decoded weights in threadgroup memory. There the last fragment holds 8 rows
where they are all that is left, a matmul that takes half the time, and one or two rows, a plan's or those of an
expert's only tile, run no matmul, each lane summing a column over them (`trellis_strip_columns`), as the GGUF
passes do. A plan's kernel holds 2 rows or any whole 8 up to 64 there (`ops::trellisKernelRows`), an expert's
tile the fragments that its rows fill.

The ABIs are in `runtime/metal/abi/Gguf.h`, which also defines the tile geometry the kernels
and `LinearGguf.cpp` share, and `MoE.h`; the image formats in
`runtime/metal/abi/QuantFormat.h`, their decoding in `runtime/metal/kernels/common/quant_formats.h`
and the decode-only value tables in `runtime/metal/abi/QuantTables.h`, which no image byte
depends on; weight loading's repack ABI is `runtime/metal/abi/GgufRepack.h`. The tables are
llama.cpp's and the decoding follows its Metal kernels: both keep llama.cpp's MIT notice in
`THIRD_PARTY_NOTICES`, which the release archive ships.

#### Tests and benchmarks

The tests' CPU reference (`dev/tests/engine/GgufFormatReference.hpp`) must reproduce the golden
hashes of upstream GGML's dequantization (llama.cpp 7ab4ee7; for PQ2_0, which upstream lacks,
PrismML-Eng/llama.cpp 01ae597) in `gguf-reference`, and `gguf-planner` checks the planner's
plans; both run in `make test-engine-cpu`.
`make test-engine-metal` runs `gguf-preparation`, which checks every format's planes, as the
production executor and its `gguf_repack` kernel write them, bitwise against the reference,
also as column windows, the alpha/beta, norm, convolution and router bytes they write and the
golden images; then `gguf-dequant`, the staged and matrix tiles' dequantizer, built with the production
Metal flags, against the half rounding of every reference weight; `gguf-rotation`, `gguf_rotate` and the
rotated PQ2_0 token gather bitwise against the fp32 butterflies and within one bf16 step of fp64,
and `gguf_rotate_int8`'s codes at their stage positions and per-block scales bit for bit against
the int8-activation rule, NaN bits where a block holds a NaN or an infinity;
`gguf-projection`, every GGUF projection through `ops::Linear` with each tile forced, so both
decode tiles run on every GPU, each in every format it takes (the register tile all but F16), the
register tile at one to four lanes and the staged one at one to eight, and on Apple10 and Apple11
the matrix tile at up to 128 rows and its row groups at up to 512, each row bitwise that of a 64-row
plan, every K split and epilogue, fused segments, every format's gate with the next
format's up and the prefill tiles, each output inside the fp64 bound of
`GgufFormatReference.hpp`, and, on Apple10 and Apple11, rotated PQ2_0 on the int8 tiles within the fp32 rounding of the exact
products of their codes, lanes and pass modes bitwise, a non-finite input's row alone not
finite, and a plan of one or two rows on the column tile in every format and in fused
triples within the bound, a fused triple's segments bitwise each one's projection alone, the
rows past its own unread and unwritten; and
`gguf-moe`: the float projections on both float tiles and the MoE layer on every GGUF
plan, the staged 8-, 16- (oQh targets') and 32-row tiles and, on Apple10 and Apple11, the matrix
tile, in every
format as each routed and shared expert tensor, against fp64, bitwise against the full grids and two
gate/up passes, every row of the matrix tile bitwise its row of the staged
32-row tiles (also over matrix tiles of every count of
live rows), the passes chained in one dispatch bitwise the passes apart, the staged ones up to 64
rows, whether their down threadgroups wait or hand their tiles over (in the grid lookup formats,
which the matrix tile sums in another order, its runs against each other, and the values it decodes
bitwise against the chunks'), a decode step routing its lanes'
rows alone, no row of no lane, and with the experts in permuted slots across a floor chunk and
elastic chunks of other, few slots, the last of fewer, bitwise as in one chunk, and refuses floor
and elastic chunks one unit short, a malformed chunk list
or chunks made for another block; `gguf-moe-e512` runs all of it at Qwen3.8-Flash-Next's 512 experts
and `gguf-moe-sigmoid` at Flint's routing, a sigmoid router's top 6 and two ungated shared slices, on
8- and 32-row tiles alone, and `gguf-moe-biased` at Inkling-2-Mini's, a biased sigmoid router, no
shared expert and the softcapped SwiGLU (with `SPLASH_TEST_FORMATS=<kQuantFormats names,...>`,
`gguf-dequant`, `gguf-projection` and the `gguf-moe` suites run those formats' sections alone, each
format with the partners a whole run gives it, so a format's change fits one hold of a shared GPU
and runs the combinations a whole run does; a name of no format is refused);
and `expert-store`, streamed experts at four shapes bitwise against the resident ones, in loads
of every kind, through a release and a restore, in a floor and three smaller elastic chunks,
beside a size of one block, which the store reads whole into its floor
chunk, and refuses a size its largest buffer holds in more than 48 chunks and a size of one
block it does not hold; `expert-chunk-layout`, in `make test-engine-cpu`, checks the chunk
layout rule itself. The goldens and how to regenerate them are
in `dev/tests/fixtures/weight-goldens/`; with `SPLASH_GGML_ORACLE=<libggml-base.dylib>`,
`gguf-reference` also compares the reference with GGML directly and prints GGML's hashes.

Two benchmark tools repeat the measurements behind the GGUF split law and tiers and the MoE plans,
with the weights DRAM-cold (each command of the projection benchmark reads a ring of weight copies
of at least 384 MiB, however small the tensor). `make benchmark-gguf-projection
GGUF_PROJECTION_ARGS='q4k 5120 8192'` times one projection (up to three fused formats and widths,
then `K` and an optional epilogue) at 1, 2, 8 and then every 8 up to 64 rows, or with a trailing
`rows=R[,R...]` at those alone, up to 512: the column tile at one and two rows, past them the matrix
tile on Apple10 and Apple11, the staged tile on Apple9, the register tile up to 32 rows and, of a rotated PQ2_0
projection, its int8 tiles (a gate/up pair also in one pass, `int8pair`), and with `rows=` past 32 rows the prefill tile, each
at every K split. It marks the device policy's pick; widths emulate core counts, since the policy
counts threadgroups per core. Or, with a trailing `prefill=R[,R...]`, it times the bf16 prefill tile
at each chunk of `R` rows (more than 32), on Apple9 the staged tile and its row groups up to 192 rows
at every K split, and for the formats the
int8-activation tile takes that tile (`prefill int8`) and its GEMM alone on codes the scratch holds
(`int8 codes`, as a SwiGLU's up runs on its gate's); the formats `float-bf16` and
`float-f32`, and `float-<format>` for a quantized format's native rows (such as `float-af8g64`),
time the float projection (`ops::addGgufFloat`, widths of any multiple of 8) on both float tiles
instead, their grids with the column tiles on x and with the row tiles, marking the device's pick
(`selectFloatPlan`); `make benchmark-gguf-moe` times one MoE layer at the 35B
shape, or at Qwen3.8-Flash-Next's or Flint's (`GGUF_MOE_ARGS='flash-next'` or `'flint'`), or at
any other (`'HxIxExK'`), on the device's plans, each decode step also as the GB/s its layer and its
expert passes alone stream its distinct experts at (`'tiles …'`: steps on the staged 8- and 32-row
tiles, then prefill chunks on the staged 32-row ones and on the matrix tile; `'chained …'`:
decode steps with the two expert passes apart and in one dispatch; `'int8 …'`: prefill chunks on the
bf16 and the int8 expert passes); `GGUF_MOE_ARGS='repack'` times the repack of
streamed experts into their slots (`moe_expert_load`, 1 to 32 jobs) and of tensors into an image
(`gguf_repack`) in the streamed formats, each plane checked bytewise against the reference repack.

### Target attention

Target attention runs once a layer for every sequence of a command, a decode step's lanes as a
prompt chunk's sequences (`ops::PagedAttention`, `SplashAttentionSequence`): one q/k projection
over all their rows, each sequence's queries staged after the one before it, and a split and a
reduce for each run of sequences whose splits fit the workspace and, in dense tiles, the 256 a
dispatch lists (`ops::AttentionPlan`), each sequence's split count as kernel selection, rule 5,
gives it, or, of a decode step's dense lanes, the one the device lists for it.

A decode step's workspace holds the most splits its lanes take together
(`ops::PagedAttention::stepSlots`): a dense step's as many as one lane's, or as fill eight
threadgroups a core where that is more, and one for every other lane, 26 MB at four lanes of
Qwen3.8-27B; a sparse step's as many as fill four threadgroups a core, which its lanes share, or one
for each tile of its lanes' two where those are more, 4.2 MB at four lanes of Qwen4-35B-A3B on 32
cores and 16.9 MB at 64.

Every kernel reads a sequence's rows from the command's layout (`ops::AttentionRows`, a
`SplashLaneRows` a sequence): a prompt chunk's as its host writes them
(`PrefillTensor::LaneLayout`), a decode step's as its selector writes them on the device
(`DecodeTensor::LaneLayout`), each within its bound, its chunk's `chunk_tokens` (a prompt sequence's
rows, a decode lane's cap), which sizes everything the host lays out for it: its staging, page
table, tiles of 8 rows or parts, partial slots and lists. The per-row kernel (q/k norm and RoPE)
takes a grid of each sequence's rows up to the largest bound, a threadgroup reading its sequence's
layout entry once, and a row or tile past its sequence's rows writes nothing.

The projection's K-head threadgroups also store their row's key and value in its page slot through
the sequence's page table (`splash_store_kv_slot`: INT8 at a scale per row and head of the largest
magnitude over 127, BF16 as it is, Qwen4-35B-A3B's NVFP4 at a scale per 16 dimensions, or Muse
Glimmer's 4-bit codes at a scale and offset per 32 dimensions). Attention reads every row's K/V from
the pages with no store of its own. The projection's kernels are compiled for each page format
(`attention_q8_qkv…`, `attention_bf16_qkv…`, `attention_nvfp4_qkv…`, `attention_q4_qkv…`).

The projection runs the geometries of `kCompiledAttention` (`runtime/ops/PagedAttention.cpp`):
query heads over KV heads of a head dimension (`_d128` in the names of 128-wide heads' kernels;
256 is unnamed) in a value order, each compiled with the variants its layers take, which a layer
selects with an `ops::AttentionVariant`. Its queries and keys are rotated by the geometry's
RoPE, or not (NoPE: `qkv…_nope`, which binds no tables); and each row attends its whole history,
or a window of the keys before it (`…_w512`: a row at position p attends p − 512 to p). A
windowed split and reduce start at the page of their tile's first row's window start
(`splash_attention_first_page`), each row masking the keys before its own, and a windowed tile's
splits stop at the 18 pages such a window reads
(`kv::windowAttentionPages`).

#### Dense prompt chunks

On Apple10 and Apple11 a dense prompt chunk runs kernels of its own
(`kernels/common/chunk_attention_tile.h`, `…_chunk…` and `attention_chunk_reduce…`), over the same
pages and masks, in a shape the accelerator's products set: a sequence's fused rows, a row of each
query head of a KV head's group after another, in parts of 32 (`SPLASH_ATTENTION_CHUNK_PARTS`), a
threadgroup of a simdgroup per 32 dimensions of a head each. A step takes a page a simdgroup: each
scores the part's rows against its page, takes their softmax in registers and leaves FP16 weights in
threadgroup memory, and then every simdgroup adds the step's pages to its 32 dimensions of the
running output, two barriers for eight pages where the decode tile takes three a page. A row's
weights are powers of two from a reference its split's first step sets and a later score raises only
as FP16's range asks, so its bits follow its own scores, whatever rows share its part.

The split's grid is the parts and splits its sequences take and no more, and it writes the rows of a
sequence of one split itself, which then, read in one pass, holds none of the workspace but its INT8
query codes; a reduce combines each other sequence's splits. A part of one split reads its KV head's
whole history, so a tall chunk over a long one asks for many times what the memory gives, and reaches
the accelerator's rate only where its threadgroups share what they read. They run split by split and
in each KV head by KV head, so that those of a moment read the same pages; and a sequence whose own
parts fill the GPU's resident threadgroups four times reads a history of twice
`AttentionCalibration::chunkPassBytes` of a KV head's keys and values or more (4 MiB on Apple10 and
Apple11, 8,192 tokens of a 256-wide INT8 head) in passes of as many (`AttentionPlanning.hpp`
`chunkRuns`), a dispatch each, and one whose parts fill them one and a half times in at least as many
splits. Every part of a head reads a pass's pages, out of the GPU's caches, before any reads the next
pass's, and carries its state, the running output and its rows' references and sums, in the slot of
its partials. The dispatches of a command run one after another, so that each reads the state the one
before it wrote. A layer of the 27B took 115 ms for 2,048 rows after 128K tokens on a 32-core M5 Max,
where tiles of 8 rows took 189. Apple9's matmul2d leaves a simdgroup's lanes other elements of a
product, so its chunks attend in the tiles.

#### Splits and reduces

A decode step's lanes in parts (`…_lanes…`, `kernels/decode/lane_attention.metal`) run the same steps
over the pages and in the partial slots of their tiles' own splits, half a tile's part of 64 fused rows
each, and mask the rows of a verify block that are off a row's path; the tile's reduce combines them.

Over INT8 pages each dense split kernel (`…q8_split…`, a chunk's `…q8_chunk…`) also has a
`…q8q_split…` entry (`…q8q_chunk…`, `…q8q_lanes…`), `q8q` for INT8 queries: it quantizes its tile's queries once
(absmax / 127 per row, by the int8-activation rule) and scores them against the INT8 keys (kernel
selection, rule 5). A geometry with learned sinks (`reduce…_sinks`) binds the layer's, an F32 per
query head, to the reduce (and to a chunk's split), which adds each to its row's softmax after the
splits, in their order, as a key with no value.

Each reduce, and a chunk's split, writes its rows as the out-projection's input
(`ops::AttentionOutputRows`, `splash_attention_output_row`): each row of a geometry with an output
gate times the sigmoid of its query head's gate in its packed row, of one without as it is, at its
packed row, or of a prefill's last layer each sequence's last row alone as row s; and where the
out-projection reads a table (`…_table16`), the table and its sums too, but for a chunk's in parts,
of whose rows the projection prepares its own. No attention row is staged, and no gate runs. The
RoPE tables are of the target geometry's pairs (`rope_build_tables`, or `rope_build_tables_p64` for
64; a decode cycle's `rope_build_tree_tables*`).

#### Attention tests

`make test-engine-metal` runs `attention-variants`, every variant through the production encoders
against fp64, and `paged-attention-plan`, the 256-wide geometries against a scalar reference and
the splits the device lists of a decode step against a host's, which takes minutes a geometry: with
a section's name after its library (`kernels`, or a geometry in a format, `24x4-dense-int8`) it
runs that section alone, in one hold of a shared GPU. `make benchmark-attention-sweep
ATTENTION_SWEEP_ARGS='--shapes flint-window,flint-full'` times Flint's two kinds of layers with
their sinks: a window of 512 keys with RoPE, and the whole history without; `--shapes
inkling-window,inkling-full` times Inkling-2-Mini's relative attention (`ops::RelativeAttention`)
as the model plans and encodes it: a prompt chunk's store of its K/V and its attention, a decode
step's of 8 or 16 rows a lane. A decode step's lanes fill its cap (`--verify-rows`), or hold the
rows `--lane-rows` gives them (`16,6,5,5`; not with an inkling shape or `--qsa`), as a served
step's do: timed full alone, a step hides what its empty tiles cost.

### Int8-activation prefill

On Apple10 and Apple11, which multiply int8 at twice their bf16 rate, a prefill chunk past one
staged tile (more than 64 rows) of a projection whose quantized segments are all in formats the
int8 tile takes runs `LinearTile::GgufPrefillInt8` (`kernels/prefill/gguf_prefill_int8.metal`)
instead of the bf16 tile (`ProjectionCalibration::prefillInt8Inputs`; Apple9, whose int8 matmul runs at
0.9x its bf16 rate, never), with int8 activations on. Those formats are three lists in
`metal/abi/QuantFormat.h`, which compile the tile's kernels and are the planner's rule
(`quant_prefill_int8_inputs`): MLX affine 4- and 5-bit in groups of 64 (`af4g64`, `af5g64`) and Q4_K of one
scale and zero point a block (Muse Glimmer's INT4), whose codes a simdgroup reads from the planes, Q8_0 and
`af8g64`, whose codes lie there as [whole bytes](#codes-of-whole-bytes), and Q4_K, Q5_K, IQ2_XXS, IQ3_XXS,
IQ3_S, IQ4_XS and IQ4_NL, on Apple11 also IQ2_XS, IQ2_S and NVFP4, whose codes a threadgroup
[looks up](#looked-up-codes) for all of its row tiles.

A projection of fewer than 512 inputs or outputs keeps the bf16 tile (`kPrefillInt8Side`), as a hyper-connection
mix's up projection does. Its down projection, where both are one Q8_0 tensor and the chunk has 16 rows a core
(`HyperConnection::takesCodes`), multiplies int8 rows that the mix's norm writes in place of its bf16 ones, a
scale to 32 inputs that holds the stream's inverse RMS (`gguf_prefill_int8_q80_l`, a simdgroup a stream); the up
projection then averages the bf16 streams themselves (`gguf_prefill_q80_u_streams`). A mix that also writes its
projection's table keeps the bf16 passes. With int8 activations off (`--activations bf16`) every chunk runs the
bf16 tiles, bit for bit, and the prefill arena holds no codes.

#### Rounded activations

`gguf_prefill_int8_quantize` writes each 64-input group of each row as int8 codes with its own scale, by the
int8-activation rule (`Int8Rows`, `kernels/common/int8_activations.h`), which a SwiGLU's up takes from its gate's
plan (`LinearInput::Int8`) rather than quantizing the same rows again; the GEMM (`gguf_prefill_int8_<format>_<e>`,
at every epilogue one dispatch per format over its segments) feeds the weights' 4- or 5-bit codes straight from
the planes into int8 `matmul2d` fragments and folds each group's affine correction, `(sa s) sum(qa q) + z (sa
sum(qa))`, once in fp32. The rows come in one of three layouts (`ops::int8PrefillInput`), so a fused projection of
`af4g64` and Q8_0 segments (a checkpoint's BF16 projections, loaded as Q8_0 under `--weights auto`, beside its MLX
ones) quantizes its rows once for each, and a SwiGLU's up takes its gate's codes where both read one.

The weights stay exact; only the activations round, per row and group, so an outlier channel costs only its own 64
inputs. A group holding an infinity or a NaN, which its codes alone would round to finite values, takes NaN
scales, so that its row's outputs are not finite, as the bf16 tile's are: a lane whose state went bad still fails
alone. A row's prefill results therefore depend on whether its chunk, with the rows of the lanes prefilling beside
it, has more than 64 rows, but not on its neighbours' values: a prefill's last layer runs its read rows alone on
the chunk's tile and keeps their bits.

#### The walk of a tile

A tile is 32 rows by 32 columns for every format, one simdgroup's but where several share it (below). `af4g64`'s
walk of K loads each 64-input group's `s` and `z` and its rows' scales with the group's codes (`Early` in
`prefill_int8_fragments`): loaded at the group's fold they were a second round trip to memory every group, the
largest part of what the tile lost to a plain int8 GEMM. `af5g64` and the MoE experts' passes below keep loading
them at the fold, where holding them over the matmuls took more time.

Threadgroups take a walk of row tiles
down each column before the next (`GgufPrefillInt8Params::walk`, `ops::int8PrefillWalk`), so a
column's weights stream once for all of them while their activations stay cached: walking every column
tile of a row tile first left the M6's 2048-row down projections about as fast as in bf16.
The walk is 4 row tiles to 2048 inputs and 8 past them. On Apple11 it is 32 past them for codes that lie in the
planes, but for a chunk whose last block would hold 9 to 15, and an even count of row tiles goes two to a threadgroup
(`ProjectionCalibration::int8PairsRowTiles`): the tile then reads the memory least, whose bandwidth the
[Neural Engine](#neural-engine-prefill) halves for the GPU while it runs (an M6 read 106 GB/s past its caches alone and
57 beside it; an M5 Max lost nothing). Beside it the FFN shapes of Muse Glimmer and of the 27B took a 12-core M6 13 to
30% less time at 256 to 2,048 rows so, and alone 3 to 9% less in `af4g64` and `af5g64`; in uniform Q4_K 3 to 6% more
over 6,656 inputs and 9 to 14% less over 19,968.

A threadgroup holds one row tile over a column tile's two simdgroups, or a stack of row tiles down one
column of 32, whose simdgroups read the same weights from their core's cache
(`GgufPrefillInt8Params::stack`, `ops::int8PrefillStack`): all of a chunk of 3, 5 or 7 row tiles
(65-96, 129-160 and 193-224 rows) where a row of stacks holds enough threadgroups a core
(`kInt8StackWaves`) or a core's share of the projection's weights is large
(`kInt8WholeStackWeights`). None of
these changes a bit: a group's int32 sums are exact and its fold, in the
groups' order, is the same.

On Apple10, where a pass of few tiles ends with idle cores and one simdgroup cannot
fill a core's matrix unit, simdgroups of a threadgroup share a short chunk's tiles of uniform Q4_K, Muse Glimmer's
INT4 (`ProjectionCalibration::int8Teams`, `quant_prefill_int8_team_format`): two or four take a part of its inputs
each and add their sums in threadgroup memory (`LinearConfig::splits`, by the chunk's rows, so that a row's last bits
follow them there), a gate and an up run in one pass, bitwise the two, and a last tile of at most 16 rows computes one
fragment. That file's prompts of 50, 100, 163 and 300 tokens took 9, 6, 6 and 1% less GPU time so on a 32-core M5
Max, and ones of 1.4K and 4K the same. Under shader validation the split sums of `af4g64` came out wrong on Apple10 and
Apple11, and Q4_K's once on Apple11, which splits none, though not without it.

The GEMM's grid is 16 threadgroups wide whatever the segment's column count: a grid of column tiles by row tiles was as
fast only where the column tiles were a multiple of 16 (M6, 2048 rows: 260 column tiles took 29% longer than 256, on the
16-wide grid 1.7%, as their columns). Uniform Q4_K on Apple10 goes in one row of grid, as looked-up codes do. A GPU
starts a grid's threadgroups in patches, not in the walk's order, and in one row nearer to it: of a test kernel's 19,968,
as many as a gate's 2048 rows take, each started 480 places from its own on average on a 32-core M5 Max, on a 16-wide
grid 5,800. Muse Glimmer INT4's prompts of 1.4K and 8K take 1.4 and 1.5% less GPU time so on that Mac. One row needs a
walk's rows cached: over 19,968 inputs walks of 16, 10 MB of codes, took this tile 19 to 28% longer than the grid on a
12-core M6, walks of 8 about as long, and that GPU's own walks of 32 up to twice as long, so Apple11 keeps the grid. So
do MLX's formats: on the M5 Max one row took `af4g64` up to 1% less time and `af5g64` 2 to 3% more.

A fused projection's segments take their tiles in turn, each on its own walk, as their own dispatches walked them: one
walk over all of their column tiles came back to a column tile's weights for the next block only after every segment's,
and took the 27B's GDN in-projection 5.9% longer at 2048 rows than its dispatches per segment (32-core M5 Max).

#### Memory of the codes

`Int8Rows` stores each 32-input group's codes in the GEMM's fragment order
(`gguf_int8_rows_position`): the four inputs a lane takes in a fragment step, in the planes' slot
order, are one word. The codes and scales are the prefill arena's `LinearTable` and `LinearSums`,
sized for a full chunk of the target's widest projection whose formats the tile takes
(`SegmentFormats::prefillInt8Inputs`; 43 MB on Qwen3.8-27B in MLX 4-bit or Q4_K, its down
projection) wherever the family runs the tile (10 MiB on Qwen3.6-35B-A3B GGUF, its 4096-input GDN
and attention outputs; 7 MiB on Inkling-2-Mini, its attention output). The tile also takes the
Neural Engine split's leading-input view. A DFlash2 draft, prepared `af4g64` whatever the target's
format, prefills on the bf16 tiles (`ExecutionPlans::draftLinear`): its prefill gains nothing from
the tile, while its context projection, the widest a prefill runs (25,600 inputs on the 27B), would
set the tile's scratch, 38 MB on Qwen3.6-35B-A3B GGUF, enough at `--max-memory 24G` to stream the
routed experts its plan otherwise holds whole.

#### Precision

Over 24 real 1K-8K prefixes the next-token KL against bf16 prefill on the GPU alone is 2.2e-3 on
Qwen3.8-27B MLX 4-bit (median 3.6e-4) and 2.3e-3 on Qwen3.6-35B-A3B MLX 4-bit, the most likely token
unchanged at every prefix. At default flags on a 20-core M5 Pro, where the 27B's Neural Engine split
takes 10 of 34 units, it is 9.4e-4, against 1.1e-3 for the bf16 tiles with the split at its own 15
units; both change the most likely token at the same one prefix of 24. Teacher-forced over 256
positions after a 4K- and a 32K-token prefill, the Q8_0 projections' int8 prefill keeps the bf16
prefill's most likely token at 93-94% of Qwen3.6-35B-A3B UD-Q4_K_M's positions (mean KL 1.6e-2 and
2.1e-2) and 92-95% of Inkling-2-Mini UD-Q4_K_M's (mean KL 0.14 and 0.29, median under 7e-4), the
true ids' NLL within 0.04 either way. Muse Glimmer IQ3_XXS's int8 prefill brings its first token
16-17% sooner from 4K to 128K tokens (32-core M5 Max); over 1,176 positions after 160 to 16K tokens
it gives a mean KL of 7.1e-3 and keeps the most likely token at 95.9%. For Inkling-2-Mini that mean
KL is about 1.6-1.9x what its INT8 attention queries alone give at the same positions (0.087 and
0.154: the build without the Q8_0 tile, `--activations auto` against `bf16`).

`gguf-projection` checks that the tile computes the
products of the inputs so rounded within the bf16 tile's error, also with an outlier input per row,
and bounds the RMS error it adds over the bf16 tile on dense inputs at 1%, that a fused projection
quantizes once and runs a GEMM per format, and that each of its segments' columns and an up on its
gate's codes are bitwise their own runs; `gguf-projection-benchmark` times it as `prefill int8`.

#### Steps that round at any rows

The steps that round at any rows (kernel selection, rule 1) run up to 32 of them on the matrix tile's grid
(`LinearTile::GgufMatrixInt8`, `kernels/decode/linear_gguf_matrix_int8.metal`), a threadgroup's eight simdgroups
taking a column of 32's 64-input groups in turn from the same codes, for `af4g64`, `af5g64` and Q4_K of one scale and
min a block: 16 rows a threadgroup, past them 32, or on Apple11 two threadgroups of 16
(`ProjectionCalibration::matrixInt8Rows`). A gate/up pair runs as two passes over the gate's codes. On the FFN shapes of
Muse Glimmer it took 4 to 12% less time than the bf16 matrix tile at 8 and 16 rows and 17 to 19% less at 32 on a
16-core M5 Pro, 1 to 4% and 9 to 10% on a 12-core M6. A decode cycle of Muse Glimmer INT4-Q4_K took that M6 as long as
in bf16 up to 16 rows, 115 ms against 127 at 32, 137 against 232 at 64 and 262 against 460 at 128.

#### `auto` against `bf16`

What `auto` moves against bf16 ([activation precision](server.md#activation-precision)): over 24 prompts of 340 to 30K
tokens the true tokens stay as likely on Qwen4-35B-A3B UD-Q4_K_M (NLL +0.003 +- 0.007, 1.35 times the KL of another cut
of a bf16 prefill), as in answers after 16K to 98K (-0.0015 +- 0.002 over 117 windows of 512 tokens, 1.17 times) and on
its UD-IQ2_M after 4K to 24K (-0.0006 +- 0.002 over 60, 1.18 times), and on Muse Glimmer INT4-Q4_K (+0.0006 +- 0.0047),
whose KL on the three of 14K to 30K is 2.0e-3 to 2.8e-2. Bf16's own KL in that table is of a prefill cut elsewhere, on
that GGUF one that ends 64 tokens sooner. On Muse Glimmer IQ3_XXS the median KL is 1.6e-3, bf16's own 0.6e-3, and the
NLL +0.005 +- 0.014. Rounding while the INT4 writes too takes the KL's geometric mean over 21 windows from 1.6e-3 to
2.3e-3, their mean staying 4.5e-3, and its mean over 56 requests of 90 to 230 tokens from 0.97e-3 to 1.66e-3 (NLL
+0.002 +- 0.005). A request that writes beside others then differs more from the same request alone, whose steps run
other tiles: a mean KL of 1.2e-3 over 588 rows of text, where `bf16` steps give 0.15e-3, but lies no further from `bf16`
than alone (1.6e-3 against 1.7e-3).

#### Codes of whole bytes

Q8_0's and `af8g64`'s codes enter a product as they lie in the planes (`af8g64`'s unsigned ones as `q - 128`,
with `z + 128 s` in `z`'s place), so each simdgroup reads its own
(`kernels/common/gguf_prefill_int8_bytes.h`): 32 inputs a product, a lane's codes of a column in one load, and
one fold for Q8_0's 32 inputs a scale or `af8g64`'s 64. A threadgroup holds both columns of a column tile and
up to four row tiles (`GGUF_PREFILL_INT8_BYTE_TILES`, a chunk's spread evenly over the fewest threadgroups), on
a walk of eight, so that its simdgroups find in the core's cache the weights and the rows that one of them
read. A barrier every 2,048 inputs keeps them within reach of each other: without it 5120 x 17408 took 15 to
34% longer on the M6. Q8_0's tile loads the next inputs' weights and rows beside each product, and folds one
fragment after the other: 1 to 3% less time on a 32-core M5 Max than with the weights alone, 3 to 4% on a 16-core M5
Pro. The rows come by row tiles, as for looked-up codes, for `af8g64` with a scale for each 64 inputs
(`LinearInput::Int8Tiles64`).

#### Looked-up codes

The IQ formats and NVFP4 hold indices of grid entries, with a sign bit an element, or of codebook values,
and Q4_K and Q5_K codes: small integers under a scale for each 32 or 16 inputs, so their int8 products
are exact. The matmuls and folds leave a simdgroup no time to look up the codes of its own 32 rows, so a
threadgroup of these formats (`kernels/common/gguf_prefill_int8_stage.h`) is up to eight row tiles down
one column of 32 (`GGUF_PREFILL_INT8_STAGE_TILES`; `ops::int8PrefillStack` spreads a chunk's evenly over
the fewest threadgroups), whose simdgroups look up 256 inputs of the columns together into one of two
stages in threadgroup memory while their products run from the other. They multiply activations by row
tiles (`LinearInput::Int8Tiles`), with a scale for each 32 inputs, which load beside the products of the
inputs before (`GGUF_CONSTANT_PREFILL_INT8_AHEAD`): 2 to 4% less time on a 32-core M5 Max. Apple11 loads them in
their turn (`ProjectionCalibration::int8ReadsAhead`): the M6 gained 2 to 3% to 10,240 inputs and lost 3 to 8%
over 17,408, and under shader validation its sums came out wrong. The sums convert and add in
fp32 once a scale of the weights, so the inputs that the finest of a projection's scales covers decide
whether a device takes the tile: from 32 on Apple10, where those formats took 10-31% less time than on
the bf16 tile at 2048 rows, and from 16 on Apple11. A chunk of fewer than 24 tiles of 32 rows by 32
columns a core of looked-up codes keeps the bf16 tiles, as cores would idle, and so does a projection in
IQ4_NL or NVFP4 whose rows end within a stage. Q4_K's and Q5_K's mins, one
for each 32 inputs, multiply the rows' scaled sums of codes, which the quantizer writes past the scales,
in one fp16 product for every 512 inputs (`int8_stage_mins`). On rows of mostly one sign, where the mins
nearly cancel the codes, as in weights quantized from values around zero, that product leaves the tile up
to 2.2x the bf16 tile's error from the exact products of the rounded inputs.

A MoE target's experts run on int8 rows too in such a chunk (`kernels/shared/moe_int8.metal`), each
pass whose routed and shared experts are in its formats (`quant_moe_int8_format`): af4g64 and af5g64 on the
tile's walk of K, and in the gate/up pass Q4_K, Q5_K, Q8_0, IQ4_XS, IQ4_NL, IQ3_XXS and IQ2_XXS on
`moe_int8_walk`, which folds a scale each 32 inputs. The folds are what holds it under the GPU's int8 rate, so
formats with a scale for 16 inputs keep the bf16 pass, and Q4_K's and Q5_K's mins add up in products of their own
until the end. The down pass of those formats stays in bf16: rounding its 512 inputs a route took as long as its int8
products saved. `gguf_prefill_int8_quantize_by_row` rounds the chunk's MoE input rows once for all the experts that
read them, each where it lies, through its route. A row's scales and what mins multiply lie side by side
(`LinearInput::Int8ByRow`): an expert's rows are scattered over the chunk, and laid out by group, as for the dense
tile, each scale took a cache line of its own, 11 to 14% of a gate/up pass on a 32-core M5 Max. A threadgroup
computes an expert's gate and up on 64 columns, and rounds their product by the same rule where the down pass takes
int8 rows. A down threadgroup runs one column tile or on a wide grid four (`MoeConfig::downColumnTiles`). An expert's
tile of up to 16 live rows runs one 16-row fragment, a fuller one two. A chunk takes the passes from the routes an
expert where they stop taking longer than bf16's (`ops::moeInt8Routes`); at 2,048 rows a layer of the 35B's shape
takes 9% less time with Q4_K gates and ups and 19% less in af4g64 (32-core M5 Max). Decode steps, smaller chunks and
other formats keep bf16 activations, and Apple9 runs none of the int8 tiles. With `--activations bf16`
every chunk's experts run the bf16 passes, bit for bit. On Qwen4-35B-A3B UD-Q4_K_M they add no rounding that shows: after
prompts of up to 24K tokens all of `auto`'s together moves the next token 1.20 times as far as another cut of a bf16
prefill does (KL, 24 windows), 1.21 times with the experts in bf16, and on Qwen3.6-35B-A3B UD-Q4_K_M about 1.4 times
(19 prompts of up to 6.4K tokens); no other model's GGUF experts were measured so, those of Qwen3.5-122B-A10B, Flint and
Qwen3.8-Flash-Next, which take them by default, included. MLX's 4-bit experts: against
1.7.0, whose dense projections already round, the next-token KL over 96 prefixes of six greedy
transcripts is 1.3e-3 (the same prefixes scored four at a time: 6.9e-4), the most likely token
unchanged at every prefix; at 2K and 32K tokens of real text it is about that of a cache hit against
a cold prefill (1.7e-2 against 1.3e-2 at 2K, 6.7e-2 against 6.2e-2 at 32K), and a second turn does
not add to it. The prefill arena holds the input rows' codes, scales and sums, 5 MB at 2,048 rows on the 35B; the
intermediate's lie in the bf16 one's place.

### LoRA updates

The [adapter loader](../runtime/model/LoraAdapter.cpp) packs the matrices of each
[LoRA adapter](models.md#lora-adapters) in BF16. It distributes the module's
scale between `A` and `B` and pads the rank to a multiple of 32. The GDN
input packs `in_proj_b` and `in_proj_a` into one segment with their ranks
combined. Muse Glimmer's attention input does the same for `q_proj` and
its `self_attn.gate_proj`: their rows `[q | gate]` share one update, whether
the image holds them as one segment or, for a GGUF that gives them two
types, as two. For GGUF, the loader reorders the columns of the GDN output's
`A` to match the model's value heads.

A module with an all-zero `A` or `B` contributes nothing. The loader still
validates and hashes it, but leaves its projection on the base path if
there are no other updates. An entirely inactive adapter retains no
adapter buffer.

For an adapted linear projection, `LinearPlan::sums` keeps the base
projection's tile and writes `W x` in FP32 without applying its epilogue.
`lora::addUpdate` computes `t = A x` in BF16 scratch. A separate
[`lora_tile` kernel](../runtime/metal/kernels/shared/lora.metal) reads
`B` and `t` in BF16, accumulates their product in FP32 and adds it to
`W x`. It then applies the residual or gated activation, if any, before
rounding the result to BF16. The vocabulary head updates its FP32 logits
in place, so it needs no extra buffer for the sums.

If either projection of a dense gate/up pair has an update, the two run
in sequence and reuse the same scratch. An update to any dense FFN
projection keeps the dense FFNs on the GPU. Other adapters leave the
[Neural Engine split](#neural-engine-prefill) available.

For a [supported shared expert](models.md#lora-adapters), only layers
with an update run an additional dense FFN. It uses the same projection
code as a dense model and reuses the combine destination for its output.
Before combining experts, `lora_shared_output` replaces the original
shared rows at the positions assigned by routing. The standard combine
then applies the scalar gate exactly once. This repeats the base shared
expert computation on those layers but keeps adapter logic out of
routing, streaming and the expert kernels.

## Sparse attention

The full-attention layers of Qwen3.8-Flash-Next and Qwen4-35B-A3B attend
sparsely (QSA): past 512 complete blocks of 4 tokens, a query row attends only
to the 512 blocks its indexer scores highest and to its tokens after its last
complete block. The indexer (four query heads and one key head of 128) keeps
each block's pooled key, bf16, in its page's index, in the index plane of the
page's extent apart from its K/V (`PageStorage::indexOffset`), which its kernels
reach through each lane's index table (`ops::BlockIndex`,
`DecodeTensor::IndexTable`), written as its page table is: a page whose K/V went
to the SSD keeps its index ([KV on the SSD](server.md#kv-on-the-ssd)). A step
projects its rows' indexer queries and keys, pools the blocks they complete from
its rows' keys and, for the tokens of a block before its first row, the
sequence's pending keys, scores every complete block for each row, a prompt
batch's rows in tiles of 64 (two MPP products of 32 rows sharing each step's
staged keys of 32 blocks) and its rows past its whole tiles in tiles of 8, a
verify lane's in one tile of its lane cap's rows, a tile's threadgroup over a
run of up to 8 steps, and selects each row's blocks into a bitmap by a radix
select of its scores: a first pass of 12 bits over the row, then a second read
of it that writes the bitmap a word per simdgroup from ballots of the scores
above the threshold bin and gathers the bin's scores and blocks into threadgroup
memory, where the later passes run, 10 bits a pass
(`kernels/shared/block_indexer.metal`). On Apple10 and Apple11 a prompt sequence
of 128 rows or more, once its rows times its blocks reach 2^20
(`ExecutionPlans::indexerCodes`), selects for less: one dispatch codes every key
and query head in INT8 at the front of the score scratch, a simdgroup scores 16
rows against 32 blocks by the codes, in registers and into fp16, and the select
reads those scores but scores by the bf16 keys the few hundred blocks near a
row's threshold. Near is within 4 * sqrt(sum over the heads of (S² |q|² +
s² |k|²) / 12), where s is a head's scale and S and |k| are the keys' largest: a
code errs evenly within half a scale, and the heads' errors are taken for
independent, although they share the key's. So the bitmap can differ from the
bf16 scores' own: on 128K prompts one row in 3,000 to 11,000 swaps one of its
512 blocks for another near the threshold, mostly where two scores tie to fp32's
last bits. Both values of `--activations` take this path. A verify step with a
lane past 128K tokens shares each row's reads out over two to eight threadgroups
(`BlockIndexer::kShardedSelectBlocks`), through a scratch that a start holds
only where its context reaches that length. The pending keys,
the raw keys of the up to 3 tokens of the block a sequence has not completed,
are its state's (after the PLE history in a state cell,
`QwenTargetDimensions::indexerPendingBytes`): a prefill writes them after its
rows and at each state it captures, and a verify's commit after the path the
lane accepted. No page holds a raw key. Queries and
pooled keys rotate by the same target RoPE row (`target_rope_pair`, the
queries' from the step's tables, a pooled key's at its block's first token),
with YaRN's frequencies and attention factor when YaRN is on. A row's
scores and bitmap cover every block up to the end of the command's rows; a prefill
chunk scores its rows in batches of 256, or of as many whole tiles of 64 as the
scratch holds of rows that long, 128 at the end of a window of 1M tokens. That
scratch, the bitmaps and the PLE rows lie over the memory a layer's mixer and
FFN work in, which runs none of them (`QwenTargetScratchBytes::transient`).

A prompt's rows are committed as they run, so the blocks they complete go
into the index. A verify lane is a block of rows from its anchor, a chain or a
tree whose layout the step's proposer writes on the device (`SplashLaneRows`,
`SplashTreeRow`), which the verify's indexer kernels read
(`ops::BlockIndexer::addTreeProjectPool`, or `addTreePool` while no lane attends
sparsely, and `addTreeSelect`): a row's position is the
anchor's plus its depth, so siblings share positions, and a block one of its
rows completes holds that row's path's tokens. The row pools it from its path
(its parents' raw keys back to the anchor, then the pending keys) into its own
block key, and nothing enters the index during the verify. A row scores the
blocks complete before the anchor from the index, and the blocks its path
completes from its path's rows' block keys, in a tile of the same MPP product
whose keys are the lane's rows' block keys; MPP gives a product's element the
same bits wherever it sits in the tile (qwen4-kernels checks it on Apple9 to
11), so a chain's rows score and select bit for bit what its tokens decoded
one a step would. A row's bitmap names the
blocks of K/V slots it reads: below the anchor's block the blocks it selects,
from there on the blocks of the slots of its path's rows in blocks it attends,
which its row mask names (`ops::AttentionBlocks::rowMasks`, a bit per row of
its lane), and the sparse split keeps a tree row inside those blocks to its
ancestors that its row mask holds. Since the anchor's block holds the slots of
the lane's first rows, whose positions fall in it whatever their depths, its
bit is that block's own. Once acceptance has written each lane's path
(`RetainedRows`), one commit (`block_indexer_commit`) writes the block keys of
the path's rows that complete a block into every layer's index and the lane's
pending keys after the path, so a block a rejected row completed is pooled
again by a later step from the committed tokens.

A layout whose attention reads the blocks its index selects
(`kv::Layout::reads`, `Reads::SelectedBlocks`, which the family layout sets
for a target with a QSA indexer) attends sparsely; such a reader requires its
values token-major (`kv::valuesTokenMajorFor`, `kv::Layout::valid`), the
storage order whose blocks are contiguous, while the dense page loop reads
every page of dimension-major ones. Only such a reader's layout holds a block
index, and only its pages can spill (`kv::Layout::spillable`). It runs
kernels compiled for 24 and for 16 query heads over two KV heads
(Qwen3.8-Flash-Next's `_kv2_g12_vt` and Qwen4-35B-A3B's `_kv2_g8_vt`, named
`_vt` for their token-major values as their pages' commit is):
a query row attends only to the blocks of 4 tokens its block mask names
within its causal history, the mask a bitmap per row over the history's
blocks (`metal/abi/PagedAttention.h`). Every four rows attend through one
list, the union of their blocks in block order, each entry a block and the rows
that attend it (`attention_block_lists`, `ops::PagedAttention::addBlockLists`).
A tile (8 of a verify lane's rows, or on Apple9 8 of a prefill chunk's) runs in
two parts of 4 rows, a threadgroup each.
The split kernels (`kernels/shared/sparse_attention.metal`) share a list out
among their splits in units of 8 blocks, at least 48 a split
(`SPLASH_SPARSE_SPLIT_BLOCKS`) or, of a short list, fewer over 32 splits
(`SPLASH_SPARSE_MINIMUM_SPLITS`), and over no more splits than the plan gives
(kernel selection, rule 5); each step gathers 8 blocks of keys (4 of
Flash-Next's in BF16), and then their values,
into threadgroup memory for the MPP QK and PV of the page loop, and the
softmax masks each row's tokens in blocks the row does not attend and past its
causal end. A tile without a list attends every block of its history.
On Apple10 and Apple11 a prefill chunk runs kernels of its own
(`kernels/common/sparse_chunk_tile.h`, `…_sparse_chunk…`), which keep the form
of a dense chunk's (`chunk_attention_tile.h`): a part is the rows of one list
for every query head of a KV head, 32 or 48 fused rows, in a threadgroup whose
simdgroups each score four of the list's blocks alone, with their keys and
values loaded from the pages into the registers of the products, so that only
NVFP4 values, which a step expands once for all its simdgroups, pass through
threadgroup memory, and a part of one split writes its rows itself. Its
splits share a list in steps of 32 blocks. A chunk reads no located blocks: its
history off the pool is staged as pages (below). Apple9's simdgroups hold a
product's operands in another order, for which these kernels are not compiled.
The union of four rows' blocks grows with the history, on a Qwen4 prompt from
1.2 times a row's 512 at 2K tokens to 2.3 at 127K, though each row still reads
its own 512. So a chunk that selects blocks shares a list between two rows
instead where the pages are INT8 and a KV head has eight query heads
(`…_sparse_chunk_pairs…`): the list holds the blocks both rows attend, then
each row's own, a step reads its keys and values once, and a product runs only
for a row that attends any of a simdgroup's blocks. The queries, a scale a row,
and the weights, a scale a row and step, are integers of 16 bits. Their high
and low bytes fill the sixteen rows of an INT8 product, which runs at twice the
bf16 rate, and the sums are exact; so this rounds less than bf16 queries and
FP16 weights do, and serves `--activations bf16`. A chunk whose rows all
attend every block keeps the lists of four, which read them fewer times.
Under `--activations auto` one product takes the heads of both rows
(`attention_q8q_sparse_chunk_pairs…`), of 8-bit queries at the same scales and
of unsigned 8-bit weights, whose values enter 128 higher: half the products,
which a chunk that selects no blocks takes too, for more rounding.
Token-major values make a block's values one contiguous run as its keys are;
the dense page loop keeps them dimension-major, on which its PV runs faster.
Within a block, INT8 keys and values lie as [32 dimensions][dimension % 8]
[dimension % 32 / 8][token] (`splash_kv_block_element`), the order in which a
lane of a prefill product takes 16 of them at once; a verify's step loads as
many a lane and writes them into its stage in four words. A
layout may also keep an index of its keys (`kv::Layout::indexDimension`), per
layer each block's bf16 pooled key, in the index plane of its pages' extents
(`PageStorage::indexOffset`, `indexSpans`), part of the page wherever the host
copies or clears it (`PageStorage::spans`).
`make benchmark-attention-sweep ATTENTION_SWEEP_ARGS='--shapes fn --qsa shared'`
times the sparse kernels over synthetic selections (`--qsa` also takes
`independent`, `overlapping`, whose unions are the ~1,500 blocks real
selections make, and `pages`), and `--qsa indexer` the indexer itself before
them; each case reports the mean entries of its lists.

Where some of a verify's listed blocks are on the SSD, a host step after the
layer's selection resolves each lane's lists, two a tile of its rows at the
step's lane cap, the lanes' one after another and a list past a lane's rows
empty, through the hot block cache (`KvBlockCache::addResolve`) into a
location per entry: the block's place in
the cache, or `SPLASH_ATTENTION_PAGED` for a block its page holds. The located
split (`AttentionBlocks::locations` and `locationPages`) reads each block where
its location says, and a command none of whose lanes reads spilled KV encodes
the splits as before. A prefill whose history is on the SSD attends through a
staging of one layer's pages, ordinary entries of a one-layer
`kv::PageStorage`: the history stream reads the spilled pages into it, and the
stage kernel (`PagedAttention::addStageLayer`, `kernels/shared/kv_stage.metal`)
copies those still in the pool, so the prefill kernels run unchanged.
`attention-sweep --located` moves the listed blocks into a block cache, checks
the located split's bits against the default one's and times it.

A block-sparse target declares its attention to the engine
(`model::SparseKvShape`, `ModelCapabilities::sparseKv`): its blocks' tokens,
the blocks a row selects and its verify rows, and the rows that read whole
pages instead, those with at most `denseHistoryTokens` of history. The memory
plan sizes the hot block cache and the floors of
[KV on the SSD](server.md#kv-on-the-ssd) from it, and the cache keeps whole
the pages those rows read. Its family code reaches K/V that
left memory through the command's `model::SpilledKvReads`: `verify` after a
layer's block lists, which locates each listed block of a page that holds
only its index in the hot block cache for the attention; `prefill` for each
chunk, which returns the table and layer of the history staged for it; and
`layerEnd` after a prefill layer, which hands the history's reads on to the
next. A command none of whose requests holds such a page encodes as without
them.

## Neural Engine prefill

The Neural Engine takes a part of a long prompt's prefill where a start measures
that this is faster: of a dense target its FFNs' channels, as follows, and of a
MoE target its [mixers' input projections](#mixers-of-moe-targets). Both are an
`ops::AneSplit`, which holds the programs, the hand-off, the breaker and the
pause.

For dense targets, Splash can split each layer's FFN by intermediate
channel (`runtime/ops/AneFfn.cpp`). Startup calibration finds the shortest
prompt chunk that benefits from the split. If a [LoRA adapter](#lora-updates)
changes any FFN projection, the GPU runs the entire FFN instead.

When the split is active, the GPU runs the leading
channels on its prefill kernels, its down projection reading a view of the
leading inputs of down's rows (`Projection::leadingInputs`) through the
prefill tiles' stride over the planes' rows. The Neural Engine runs the rest as one W8A8
program, Hadamard-rotated int8 activations and per-row int8 weights
(`runtime/ane/Program.mm`): a step takes the smallest of
its functions that holds it, one every 128 rows from 512, all reading and
writing surfaces sized for the most rows a step holds. The program holds the
functions of the split's shares alone (`AneFfn::programRows`): of one share,
one step's to 2048 rows (13); of a share of each kind of command, one step's to
1,024 rows and the halves' to 1,024 (10), which Apple9's ANE compiler takes
where it refuses 22 (`ANECCompile() FAILED` on an M4, each time). On
Apple11's Neural Engine and later's a function runs gate and up in blocks of
1,024 of its channels, each block through its scales, SiLU and product
before the next; every other family runs each projection whole (`AneFfn.cpp`,
`gateUpInBlocks`): with Qwen3.8-27B the blocks took an M6's requests' first
tokens 10-12% sooner from 1,024 rows, while on M5 Pros and an M5 Max they
took the ANE alone 1-7% longer at every function the program holds, and they
add 20-45% to the program's compile everywhere. The ANE
service holds memory for a loaded program's intermediate values, which its
functions share: 13 programs of one function each held it 13 times (3.25 GB at
the M6's share, against 0.67 GB for the one program). A command queues all its
evaluations once it is submitted, one a layer of each step but the last
layer's, whose rows are read and which runs on the GPU alone; the ANE's client
holds at most 127 in flight for a program (its queue depth, macOS 26.5 and
27.0) and would make the 128th wait 10 s and fail, so two steps take a model of
at most 64 layers (Qwen3.8-27B's 64 queue 126) and one step one of at most 128
(`AneFfn::fits`). The ANE's driver powers it off 6-12 s after its last work;
the next command's first evaluation then waits 56-91 ms in its enqueue while
the ANE powers on and loads the program again, which the GPU's work up to its
first wait overlaps: the first token after an idle came 26-94 ms sooner on
M5 Pros, an M5 Max and an M6 than with the evaluations queued before the
submission. An evaluation's time, which the breaker judges, starts once its
enqueue has returned and the evaluation before it has reported, so neither the
wake nor a wait behind another is in it. The GPU requantizes the
ANE's weights from the block planes one layer ahead into double-buffered
IOSurfaces, in a pipeline of the planes' format (`ANE_FFN_CONSTANT_FORMAT`), and
adds the ANE's partial down projection to its own. A shared event for each step
of the command orders its evaluations between the GPU's packing and that join
inside the one prefill command (`metal::EventStep`); a signal ends a Metal
command buffer, two with no work between them one, so the queue holds 512. A dense target's mixers stay on the
GPU, as does every decode.

A dense FFN whose output passes a post norm before it adds to the residual
(Muse Glimmer's) splits too (`AneFfn::End::PostNorm`, from the layout's
`ffnEndsOnResidual`). The norm is nonlinear in the FFN's whole output, so it
runs in the join, once the ANE's part is added to the FFN's bf16 rows, and
adds their norm to the family's fp32 residual stream in place
(`Normalization::addRmsResidual`, `QwenTargetDimensions::residualElement`);
the GPU's part adds its down projection to
rows of zeros of the split's own, as the prefill tiles read a view of leading
inputs through their residual epilogue alone (the rows of a step: 14 MB on
Muse Glimmer, 27 MB where a step holds a whole chunk; the split's planned memory
holds them). The layer loop joins every step before its rows are read, so each
step's norm runs before the rows it writes are. The input rotation takes rows of
whole 128-value blocks, a run of at most 8 a simdgroup (`AneFfn::rotateThreads`): 8
simdgroups for every multiple of 1,024 up to 8,192, as before, and 13 for
Muse Glimmer's 6,656.

A command of 1,024 rows or more runs as two steps, its rows' halves
(`AneFfn::firstStepRows`, each at least one step's least 512 rows), so that the Neural
Engine runs one step's FFN while the GPU runs the other step's mixer: a step's
mixer needs only the K/V and the state of the rows before it, which the step
before wrote at the same layer. Each kind of command, one step or two, takes a
share of its own (`AneFfn::Shares`), the larger for two steps, whose ANE runs
beside the mixer too: both in the one program over the same weight surfaces,
which hold the ANE's channels in descending 512-channel units, the last
first, so that each share's channels are their leading rows (and down's
leading inputs), which its functions read; down's per-row scales are each
share's own, so that a command of one step stages the weights a split of that
share alone stages, and computes what it computes.
A dense target's group tensors hold places of 1,024 rows
(`RuntimeGeometry::prefillChunks`), two for a command. A chunk's views run from
its place to the tensor's end, so that a command of one step takes its rows
whole; a group's scratch cell, which carries a lane's state from a chunk to the
next, holds every GDN layer's convolution state (`PrefillArena::groupCell`): the
recurrent states lie in the lane's next cell, where the scans go on in place.
The layer loop (`QwenTarget::addPrefillLayers`) adds the steps' mixers and FFNs
in turn and joins each step's FFN, with the draft's capture of its rows, right
before that step's next mixer. A step's evaluation thus has the other step's
whole layer to end in, and the next one waits for it with its rows packed, so
the Neural Engine runs through the hand-offs; each step has surfaces of its own
for its rows and for what the ANE makes of them. A layer's weights go into the
set of the layer before the last, which the second step's add stages, once both
of that layer's steps have joined.
On Qwen3.8-27B MLX 4-bit, with 1.7.1's kernels, a full chunk's layer took the
GPU alone 37.0 ms, of which 23.6 were the FFN, and the Neural Engine's whole FFN
56 ms at 2,048 rows (19.5 int8 TFLOPS, 20-core M5 Pro): one step's split, the
ANE idle through the mixer, took 31.9 ms. Every row computes what one step of
the command's rows computes, and each share of a split of two what a split of
that share alone computes (`ane-ffn split`).

### Mixers of MoE targets

A MoE target's experts leave the Neural Engine nothing to split: a tile's rows
route to other experts than the next's. Its mixers begin with one dense
projection of every row, the queries, keys, values and gates of an attention or
a GDN layer in one matrix. The Neural Engine takes that projection whole
(`runtime/ops/AneMixers.cpp`), of the Qwen MoE families
(`QwenHybridLayout::overlapsMixers`): Qwen3.6-35B-A3B, Qwen3.5-122B-A10B,
Qwen4-35B-A3B and Qwen3.8-Flash-Next. Inkling-2-Mini's mixers project several
inputs with convolutions between them and stay on the GPU, as do Flint's.

The projection is what its layer waits for, so within one chunk the GPU would
wait too. A command therefore holds two chunks, the halves of its rows in whole
attention tiles, 4,096 rows at most, which take turns at each layer
(`QwenTarget::addOverlappedLayers`): the first chunk's mixer and experts, then
the second's, which scans and attends from the state and the K/V the first left
at that layer. A turn ends with the next layer's normalized input, which goes to
the Neural Engine; the GPU then runs the other chunk's turn and finds the
projection done. The first layer's projection runs on the GPU, which would only
wait for it. The two chunks may be one prompt's or two prompts'. They share the
prefill scratch but the few tensors that live across a turn (`ownsRows` in
`Qwen4Steps.cpp`), so a turn leaves nothing else there, and a command whose
chunks take turns has no [lead](#which-prompt-leads).

A layer's weights are converted to fp16 on the GPU a layer ahead, into the set of
two that the layer before the last used, and the rows are divided by their
largest magnitude, which the join multiplies back. The Neural Engine takes fp16
values under 2^-14 for zero, so each layer's weights are first multiplied by the
largest power of two that keeps every sum of products within fp16's range, and
the join divides by it: over Qwen4-35B-A3B's layers this took the largest error
from the GPU's projections from 0.15% to 0.12%. Two programs each project half
of the output channels, which an Ultra's two Neural Engines run at once and one
engine runs in the time of the whole; a function multiplies the two halves of
the input apart, which takes an M3 Ultra 24% less time at 2,560 values. Each
program holds a function for 256, 512, 768, 1,024, 1,536 and 2,048 rows for each
width, and a chunk runs on the least that holds it. A row's result does not
depend on its place, its neighbours or the function. One evaluation of each
program a chunk and layer fits the client's 127 in flight up to 64 layers.

The split serves a target whose weights lie in memory whole: where the experts
stream, the layers wait for the SSD. A [LoRA adapter](#lora-updates) that
updates a mixer's input projection keeps the GPU alone.

A prompt that prefills alone takes commands of two chunks
(`CommandLimits::overlapRows`), and so do two short prompts together; beside a
decoding lane of its priority a command holds a chunk at most, so that the
[gap](#units-beside-decoding-lanes) stays what it is, and overlaps its halves
where it reaches the split's least rows. On an 80-core M3 Ultra, a cold prompt's
prefill took:

| Tokens | Qwen4-35B-A3B | Qwen3.8-Flash-Next | Qwen3.6-35B-A3B |
|---|---|---|---|
| 2,048 | 561 → 502 ms (−10.6%) | 1,162 → 1,006 ms (−13.4%) | 482 → 388 ms (−19.4%) |
| 4,096 | 1,141 → 889 ms (−22.0%) | 2,356 → 1,824 ms (−22.6%) | 981 → 727 ms (−25.9%) |
| 8,192 | 2,318 → 1,816 ms (−21.7%) | 4,775 → 3,712 ms (−22.3%) | 2,071 → 1,564 ms (−24.5%) |
| 32,752 | 9,571 → 7,557 ms (−21.0%) | 19,627 → 15,363 ms (−21.7%) | 11,239 → 9,189 ms (−18.2%) |

(Q8_0 GGUFs, Qwen3.6-35B-A3B as UD-Q8_K_XL; GPU time of one prompt over INT8
KV, `decode-profile` with `--ane off`, `on`, `on`, `off`, runs of a side within
0.5%.)

### Context beside the split

Startup decides the split on the loaded model before it allocates the KV cache
(`runtime/engine/AneSplitStartup.cpp`), once it has built the memory governor,
which is the same with the split or without, every step arithmetic.
`--disable-ane`, a target the split does not take
and a Mac whose private ANE interface does not resolve (`ane::unavailable`,
which compiles nothing) leave the GPU alone; a target whose layers it
does not take, or a Mac without the interface, says why, one with neither a
dense FFN nor a mixer it takes says nothing. The split's buffers are a memory category of their own (`Neural Engine
split`), which comes out of the KV cache, the more of it the more channels the
ANE takes: with `--max-context` the split takes at most the channels whose plan
still holds that context, and if even the fewest do not, the GPU runs alone and
the start warns how much context any split leaves. With none asked the split
leaves at least half of the GPU alone's and takes at least half of the units,
or does not run: with the memory Muse Glimmer's INT4 file leaves on a 24 GB Mac,
an M6's split of 3 of 39 units took 45% of the context and prefilled no
faster, where one of 22, for half of a larger context, prefilled 1.4K tokens in
27% less time.

The automatic SSD cache [gives way](server.md#memory-and-context) to the FFN's
split.
While the split may run, the plan holds the largest split the model could take
(all its channel units but one, or the most whose plan holds the context asked,
or with none asked that half), whatever the split then takes, so that without
`--max-context` every start of a model on a Mac serves the same automatic
context, which the log line names beside the context without the split (`context
61,433 tokens (73,721 with --disable-ane)`); once the Neural Engine refused this
Mac's split of the model twice in a row the plan holds none, and the start
serves the GPU alone's. A split that fails leaves the GPU alone at the same
context, and the memory the split would hold stays with the KV cache.

The server's relaunch of the engine after a failure keeps the first engine's
context: the server passes that context
(`serve-native --relaunch-context`) beside the first engine's `MAX_CONTEXT`,
and the relaunch is planned as the first engine was. One of the automatic
context decides the rest as that engine did, the SSD cache's staging among it,
and its split takes at most the channels whose plan holds the context,
calibrated within them and remembered for them, or leaves the GPU alone with a
line, not the warning a refused `--max-context` gets. A relaunch whose plan
holds less, as once the Mac's memory budget shrank, serves that, with
`--max-context` too, and the server serves it from then on
([engine restarts](server.md#engine-restarts-and-sleep)).
`--disable-ane`, a target the split does not take and a Mac without the
interface serve the context without the split.

The mixers' split takes its memory whole or not at all: surfaces for two chunks
and two layers' weights, and the prefill scratch of the second chunk
(`ModelMemoryPlan::overlapChunks`): 223 MiB on Qwen4-35B-A3B, 14 of them
scratch, and 310 MiB of surfaces on Qwen3.8-Flash-Next. It runs where the plan
with it holds the context asked for and as many requests at once as the plan
without.

### Set-up and calibration

The start sets the split up as its warmup's last step (`engine::finishAneFfn`),
with the GPU time of the runtime's first warmup, a prefill of a full chunk on
the GPU alone: after the other steps, once the memory audit has given back what
the engine does not keep idle, so the split is calibrated and loaded at the
least memory the engine holds, and on the runtime's own prefill buffers, so that
once it serves it holds no memory past the plan's (calibration times no split of
more units than the plan holds); the audit runs again with it. The runtime and
the scheduler take the split from their next command
(`RuntimeModel::setAneSplit`), and a prefill of the least rows it takes creates
its kernels, one per GGUF format, before a request waits on them (skipped where
memory is refused it).

The start logs `Setting up the Neural Engine FFN split (splash serve
--disable-ane keeps the FFN on the GPU)` first, so that a fault in the private
client that ended the process would leave the way around it above, and, when it
calibrates (below), times the split as a prefill runs it
(`runtime/ops/AneFfnMeasurement.cpp`): commands of layers through `begin()`,
`add()`, `commit()` and the handoff, each split layer after the GPU alone's FFN
of the same layer, a stand-in for the mixer, which the GPU's layer alone timed
alike right before it takes away again, the median of three: the GPU's pace
moves as the ANE's programs compile (an M4 MacBook Air's full-chunk layer read
352.9 ms first and 470 once it settled), and a GPU alone read before them had
made its split layers 117 ms longer and its fit's gate 117 ms shorter, 1.2%
short of no gain on a Mac where the split prefills 77-93% faster. The gate takes
the GPU alone read beside the 0.8 share, last.

On five FFN layers spread over the model's depth, with the ANE taking the
512-channel units nearest 0.4 and 0.8 of them (16 and 32 of a model of more than
40, within the limit below, or the most the plan holds and half of those) in
programs of one 2048-row function, which the ANE service keeps once compiled, it
times the split layer and its GPU part alone, and the GPU's layer alone, each
over commands of the first four full-chunk layers, the fifth staged; at 0.8 also
the Neural Engine's own time of a step of 1,024 rows, the program holding both
functions.

The start fits `T(s) = max(A(s), G(s) + u·A(s))`
(`runtime/ops/AneFfnCalibration.cpp`), a full chunk's split FFN layer of one
step: G the line through the GPU part's timings; A, the ANE's part, proportional
to its channels through the split layer at 0.8, where the ANE's part takes the
longer on every Mac measured (where the plan holds fewer units, it can take the
shorter at the most of them, and A is too steep past those alone, which the
choice does not weigh); and u the bandwidth the ANE's part takes from the GPU's
beside it, the split layer's excess over G where G takes the longer (on the M6
the GPU's part runs a tenth to a third longer beside the ANE's at 0.4). It takes
the units whose T, or T a unit either way, is least at its longest, since the
timings can put T's least a unit off: a unit past where the ANE's part takes the
longer costs the ANE's time per unit, a unit short of it the GPU's, and on an M5
Max and an M5 Pro the ANE's is the longer (1.7 ms a unit of the full-chunk layer
against 0.6 and 1.1 ms), on an M6 the GPU's (1.9 against 1.2 ms), all with
`--activations bf16`.

For two steps it takes the rest of the GPU alone's layer of a full chunk, the
mixer M, from the warmup's prefill, its GPU time over the layers less the FFN
layer it timed, and fits `T(s) = max(H(s), M + G(s) + u·H(s))` from the same
timings, H the ANE's two half steps' evaluations, whose hand-offs the other
step's work hides, proportional to its channels through the step of 1,024 rows
at 0.8; it takes the units whose T is least where T gains 5% on the GPU alone's
whole layer and a command of two steps fits the evaluations in flight (above).
Two steps then take every command of 1,024 rows or more: on an M6, two M5 Pros
and an M5 Max, with Qwen3.8-27B in MLX 4-bit, UD-Q4_K_M and UD-IQ3_XXS, two
steps beat one from 1,024 rows on each, and on the M6 from 672 (the 2-4% this
gives up there); half steps timed at each start had put the boundary at 1,541 to
1,665 rows on the M5 Pros and the M5 Max, where two steps already won 1-10%,
since those timings leave out what the ANE's and the GPU's work cost each other
while they overlap, and below 896 rows the M5 Max's half steps stalled the GPU
at random. Where two steps gain too little, as where the ANE is too slow beside
the mixer, nothing pipelines, and the start's line says which it chose.

The start fits u at 0.4, then again at the units it chose, nearest T's least,
from their split's full-chunk layer timed as the fit's were, on the same four
layers (a mixed quantization can give the model's first layers other formats
than the rest's, which would bias u); where that fit chooses other units, their
split is prepared and timed in turn, and serves if it splits every chunk the
first splits, none of them more than 2% longer, the first otherwise, as where
the refit's split cannot be timed or the other split prepared (a first split
that does not prepare again leaves that start the GPU alone and the calibration
of the first units remembered for the next): the refit took Qwen3.8-27B
UD-Q4_K_M from 9 of its 34 units to 10 on an M5 Max, whose full chunk prefilled
1.5-2.0% faster but which split chunks from 780 rows against 575, so that chunks
of 640 and 672 rows ran 12% slower, and 9 serve. Where the ANE's part takes the
longer already at 0.4, as on a 32-core M5 Max by default, 0.4 leaves u at none
and T short of its least comes out too short: half the calibrations of
Qwen3.8-27B took 6 units, which prefill chunks of 1,024 to 2,016 rows 1.4-1.5%
slower than 7, while the split layer of 6 units (13.8 ms against G's 13.2: u =
0.06) chooses 7.

On Qwen3.8-27B the calibration takes 8 of the 34 units on an M5 Max, 14-15 on an
M5 Pro and 25-26 on an M6 with `--activations bf16`, the best each Mac's sweeps
measured. By default the int8-activation tile makes the GPU's part faster, so
the split takes fewer: 10 on a 20-core M5 Pro and 7 on a 32-core M5 Max. On an
M6, Qwen3.8-27B UD-IQ3_XXS takes 25 units in one step from 512 rows and 33 in
two steps; a start beside a build of four compile jobs took 22 units in one
step. The split runs if T there gains 5% on the GPU alone. One program holds
both kinds' functions (above): the start times its one-step functions (below) on
a split of its own before it builds the split that serves, which loads the same
program.

### The remembered split

A start calibrates the split once for a Mac, a model, a macOS version, an engine
build, `--activations` and the most units its memory plan holds, and remembers a
split it found (`remembered-*` in the cache directory below): the units of each
kind, one step's least chunk, the GPU alone's FFN layer at 512 and 2048 rows and
the mixer beside the latter. Across many starts over hours of prefill on an M5
Max, an M5 Pro and an M6 the timings chose the same units within their noise,
while timing every start cost 3-8 s, and a start whose timings strayed could
change the share, each share compiling a program of its own (half a minute on an
M6). That no split gains enough is not remembered, and the next start calibrates
again: an M3 Ultra calibrated beside two serving servers found no chunk that
beat the GPU alone (84.0 ms a full chunk's split layer against 62.8) where a
quiet one splits 0.41 and prefills 32-34% faster, and remembering that served
every later server on the Mac the GPU alone. Later starts take a split untimed:
they build it, check it as below and serve, unless it was calibrated on a busier
Mac, which its mixer shows: where it reads more than a tenth longer than the one
the start's prefill gives, beside its GPU alone's FFN layer, the start
calibrates again.

A Mac busy beside a calibration reads its mixer long, and its chunks too: on a
20-core M5 Pro, Qwen3.8-27B UD-Q4_K_M under load read 23.84 ms against 19.36
idle (+23%), its FFN 36.95 against 36.92, and split chunks from 1,798 rows in
one step and none in two against 512 and 1,127 idle. Where the load is another
process's prefill, the GPU alone's FFN reads long too, and a quiet start's mixer
beside it reads shorter still: the same Mac's MLX 4-bit under 8K prefills chose
no one-step units and 0.65 in two steps, whose next quiet start read the
record's mixer 21.6 ms against none and calibrated again (0.29 from 770 rows,
0.41 in two steps). The warmup's mixer repeats within 0.7% from one start to the
next on every Mac measured, a cold first start beside the ANE compiler's work
included. A start busier than its calibration's never drops it.

### Calibration of the mixers' split

The mixers' split has nothing to choose but its least rows. Once the start has
prefilled a full chunk on the GPU alone, it builds the split, checks every
function against the GPU's projection of the same rows, within 1% of its
root mean square, and times whole prefill commands over the model's first five
layers (`RuntimeModel::timePrefill`), as the split's gain lies in what the chunks
overlap: 4,096 rows with, alone, with, with and alone, the first untimed as it
wakes the Neural Engine. Where that gains less than 5% the GPU alone serves;
otherwise the start halves the rows while they still gain 5%, down to 512. It
took 3.0 s on an M3 Ultra with Qwen4-35B-A3B, and later starts, which recall it,
1.6 s. The record is the FFN split's, under a key of its own, and is dropped for
a busier Mac's in the same way. Two starts in a row without a gain or without a
split leave the GPU alone until the key changes, or until `--recalibrate-ane`; an
M5 Max's GPU is quicker alone, so its later starts say so in a line of the log,
not in a warning.

### Refused splits

A Neural Engine's compiler may refuse a dimension of a function past 16,384,
and the ANE's channels are the one the share sets: an M3 Max's on macOS 27.2.1
refuses Qwen3.8-27B's two steps at 33 units, 16,896 channels, which an M6's on
macOS 27.0 compiles and serves (#1062). Where the Neural Engine refuses a split
that gives it more than 16,384 channels a function, calibration, and a given
share, prepare the same shares cut to the units within them (32 of 34) before
the refusal counts, and keep those; a Mac that compiles more keeps its choice.

Beside the remembered split the start keeps how many starts in a row the Neural
Engine refused a split (`ane::Refused`: its service did not compile, load or run
the program, in calibration's timings too, or the check below failed): a start
whose split serves keeps the record with none, the first refusal of a remembered
split leaves the next start to calibrate again, and the second in a row, of a
split calibrated, remembered or calibrated again, leaves the GPU alone,
uncalibrated, until the key changes. A split refused now and then stays on; one
the Neural Engine refuses each time, as one whose every evaluation fails, costs
two calibrations at most.

Any other failure to build the split, as Metal refusing memory, keeps the
calibration: that start runs the GPU alone, and the log says what the next
start does. A start with `--recalibrate-ane` reads no record: it
calibrates as a first start does and replaces the record with what it finds,
its refusals counted from none; no gain leaves the record as it was. A start
that two refusals leave on the GPU alone names it in its warning, beside the
app's Recalibrate Neural Engine setting, which passes it.

### Checks of a split

The start then builds the split that serves and checks every function of its
program against the GPU alone (`AneFfn::verify`): at the function's own rows
over two layers, which stage the ANE's weights through both sets, with the
ANE's output filled with NaN first so that rows it leaves unwritten show,
against the leading rows of a full step on the GPU alone, which computes every
row alike whatever the step's rows. The outputs must be finite and differ from
the GPU's by at most 10% of what the ANE adds over the GPU's part; int8 leaves
2.5-2.8% on Qwen3.8-27B.

A start that calibrates first times the GPU's FFN layer alone at 512 and 2048
rows and the split layer of every one-step function of the program that serves
(to 1,024 rows beside two steps, to 2048 without), on a split of its own over
the four layers the fit timed, as many to a command, so that the splits it
compares are timed where it fitted them; and it splits the chunks from the least
rows from which every larger chunk's split layer of one step takes at most 2%
longer than the GPU's at the chunk's rows. Each kind stands on its own: two
steps are asked whatever one step's fit chose, and where one step splits no
chunk below two steps' 1,024 rows they serve alone from 1,024 where they gain
(the record keeps the units that name the program, one step's, or two steps'
where one step's fit chose none, and no least rows). Where neither kind gains
the GPU alone serves, and nothing is remembered: the next start calibrates
again. Six calibrations of Qwen3.8-27B MLX 4-bit on an M5 Max timed each
function's split layer within a range of 3.2% of its mean for the median
function, 6.1% at most, where over the model's first layers, about 4,096 rows of
layers to a command, it was 3.6% and 10.9%; both chose 7 units, from 822-1,028
rows against 816-1,313. Every row count is checked, since a batch's chunk sums
its lanes' rows: an evaluation costs the ANE its function's rows, which a chunk
pads up to, and the functions do not cost it in proportion to their rows (on an
M5 Max 640 rows take 93% of 768's). On an M5 Max with Qwen3.8-27B at 0.24 that
is 540-850 rows over calibrations.

### When the GPU runs the FFN alone

The GPU runs the FFN alone if no share or chunk gains enough, or the ANE or one
of its functions is unavailable or fails the check, as under Metal's validation
layer, whose wrapped shared events the ANE cannot share. The start warns of a
failure, as of a refused `--max-context`, and `--disable-ane` silences both;
only cancellation, an interrupted wait for the ANE's service or a backend that
stopped serving ends the start. Startup logs which (`Neural Engine FFN split at
share ...`).

The split's program also holds buffers in the ANE's service, outside Metal,
which only the host's free memory shows: on Qwen3.8-27B about 0.7 GB at the M6's
share and 0.2 GB at the M5 Pro's, against 0.5 and 0.26 GB of the split's own;
the governor meets them while serving as it meets other applications' memory.
The first start compiles the ANE programs, about 9 s on an M5 Max (27 s for
calibration's share 0.8) and half a minute on an M6; the ANE service keeps them
under a hash of their source, which stays in `splash-ane` of the per-user cache
directory (`getconf DARWIN_USER_CACHE_DIR`), so later starts load them, in about
0.1 s, until macOS clears that directory. Startup gives the service 210 s to
compile and load a program, after which the GPU runs alone: the private client's
work for every program runs in turn on one queue (`runtime/ane/Program.mm`), so
work queued behind a service that stopped answering runs out of its time too.
Its requests run at user-initiated QoS, which orders the ANE's queue ahead of
default, utility and background clients' work (media analysis, indexing) but
does not cut short an inference already running: at default QoS, behind a client
at user-initiated, each evaluation of a 20-core M5 Pro's split waited 234 ms
instead of 12.

### Failures and pauses while serving

The ANE computes in fp16, whose range (±65504) bounds a split layer's gate
pre-activations and its intermediate values over each token's input peak; it
leaves its output's token scales to the GPU's join, in fp32. While serving, any
failure of the ANE's work stops the split for the life of the process
(`runtime/ane/Handoff.mm`): an evaluation that fails, cannot start or has not
completed 2 s after the GPU raised its event (Metal fails a command buffer whose
wait stays unmet for 5 s), or a value the join reads that is not finite. The CPU
then raises the event to the GPU's last wait, the chunk runs again on the GPU
alone, which computes what it would have, as does every chunk after it, and the
engine logs `Warning · Neural Engine FFN split stopped (...)`. A signal under
way can undo that raise, as after about one in 200 failures injected on an M5
Max: Metal then fails the command, and the engine restarts.

A split that loses to the GPU alone pauses, after a chunk whose results it keeps
(`ops::ane_ffn::Breaker`, `ops::ane_ffn::Pause`): a command whose ANE
evaluations, each from the notice of the GPU's signal to start it, or the report
of the one before it where that is later, to its report, took as long as the GPU
alone's FFN layers of their functions' rows, on the line through the timings
calibration took, or for pipelined steps its whole layers, the mixer calibration
took added. The GPU waits on the ANE at every layer, so such a command was
slower than the GPU alone. The GPU then runs every chunk alone for 5 minutes and
the engine logs `Warning · Neural Engine FFN split paused (...)`; the next
command split after that probes: one that wins resumes the split, and a later
loss pauses it for 5 minutes again, so that a server that meets a busy ANE now
and then never pauses for longer; one that loses too stops the split the same
way as a failure. The start's calibration is kept: a loss says the ANE was busy,
not that the calibration is wrong, and a start that calibrated again beside the
same client would read the ANE slow and find a small share or none. A record
taken beside another client of the ANE, whose mixer reads as a quiet Mac's,
serves as it is until macOS or the build changes, or until a start with
`--recalibrate-ane` calibrates again.

Another client of the ANE made a 20-core M5 Pro's split commands take 1.77 times
the GPU alone's layers at the split's priority and 12.7 times behind a higher
one, and the split paused after the first; a healthy split's commands come
nearest the line at one step's least rows, where calibration lets a chunk split
at up to 1.02 of the GPU alone but the breaker judges the ANE's part over the
function's own rows: 0.83 of it after 15 s idle and 0.82 after minutes of
prefill on that M5 Pro, 0.77 and 0.76 on a 16-core one, 0.88-0.90 and 0.86-0.87
on an M5 Max and 0.53 and 0.52 on an M6 (Qwen3.8-27B); two steps 0.37-0.76. A
given share (`--ane-ffn-share`) takes no timings and never stops for it.

The idle release (`--idle-release`) unloads the program, so that the ANE's
service gives its buffers back while the engine is idle, and keeps the split's
own, which the residency keep-alive unwires (`AneFfn::release`); the next
request loads the program again after the weights (`AneFfn::restore`), in about
0.1 s, and logs `Neural Engine FFN program reloaded in N s`. A program that does
not unload or load again within 10 s stops the split like a failure while
serving, and the request runs on the GPU alone. A split that stopped unloads its
program at the next idle release once the ANE has reported every evaluation, and
keeps it unloaded.

The mixers' split stops and pauses in the same way, its evaluations judged
against the GPU alone's whole layers; a command then holds a chunk again
(`Runtime::commandLimits`), and one that ran again on the GPU gives the bits
of a server that never had the split.

A split command's Metal command buffers run a layer each, or half of one in two
steps. The one in four whose layer attends to its whole history takes longer
with every token of it, the others do not, so the engine judges a command's
buffers together. A command whose longest buffer took more than 1 s and ten
times what nine in ten took stalled: the engine logs `Warning · Neural Engine
FFN split: a buffer of a command took N s against a median of M ms; the Neural
Engine was late` when its longest evaluation took half the excess or more, which
the breaker counts already, and `the GPU was late` otherwise, which it does not,
as the GPU alone would have been as late (`ane_ffn::late`). A command whose
median buffer took twice or more what the GPU alone takes its layers, and the
breaker finding it not losing, shared the GPU with another process's work, which
slows every buffer of it alike: the engine logs `Warning · Neural Engine FFN
split: a command's median buffer took N ms against M ms on the GPU alone; the
GPU was busy with another process's work` (`ane_ffn::shared`). On a 20-core M5
Pro with Qwen3.8-27B, beside another process's compute buffers of 1 s back to
back, split commands took 10.6-21.1 times the GPU alone's time over their layers
and the GPU alone's own 2,048-row commands 18.4-20.0 s against 2.4, while the
Neural Engine's time over them stayed as it was; over minutes of cold prompts
beside display sleep and wake, the screen saver, every core busy and memory at
the system's warning, split commands took 0.80-1.33 of it. On a 16-core one the
median buffer took 0.75-1.21 of the GPU alone's time, the same over 49K tokens
of history as over none, and 2.6-6.9 beside such buffers all through a command.

### Rounding of the split

The split's int8 rounding moves its next-token distributions: on
Qwen3.8-27B over prose and code prefixes of 0.8K to 8K tokens, its KL from the GPU alone in bf16 activations is
about 3e-4 for the split's own rounding at an M5 Max's 0.21 of the channels,
9e-4 as served there (0.21, and 0.29 in two steps; MLX 4-bit, whose GPU part
keeps its int8 activations), 9e-4 on a 16-core M5 Pro at 0.47 and 0.68 in two
steps (UD-Q4_K_M) and 4e-3 on an M6 at 0.74 and 0.97 in two steps
(UD-IQ3_XXS), the most likely token unchanged at every prefix whose likeliest
token the GPU alone puts 0.1 or more ahead of the next. At default flags an
MLX model's GPU alone rounds its own activations to int8
([int8-activation prefill](#int8-activation-prefill)), 1e-3 from bf16 on the
same prefixes and up to 7.5e-2 at single ones, so the split's KL from it
measures both, and where the two differ most the split, which rotates its
values before it rounds them, is the nearer to bf16; `splash serve
--disable-ane` keeps the FFN on the GPU, and
`backend-benchmark --ane-ffn-share` runs a given share over chunks of
`--ane-ffn-minimum-rows` rows or more (512 by default, below 1,024), in two
steps from 1,024, as a calibrated split does;
`backend_regression` runs every round at the share and least chunk rows that a
start of the candidate calibrates, the larger share of a split of two in both.

The mixers' split rounds in fp16 where the GPU's projection rounds in bf16
outputs: against the products in fp64 both err by 0.17-0.18% of the projection.
Every rounding moves a MoE target, whose routes turn on near ties, so the split
moves it as far as a prompt cut elsewhere moves the GPU alone. Over code and
documentation, 325 positions each of prefixes of 1.5K to 8K tokens
(`teacher-logits --ane on` against `--command-rows 1312`), the KL from the GPU
alone:

| | the split | commands of 1,312 rows on the GPU alone |
|---|---|---|
| Qwen4-35B-A3B, code | 0.0068 | 0.0060 |
| Qwen4-35B-A3B, documentation | 0.0121 | 0.0130 |
| Qwen3.8-Flash-Next, code | 0.0096 | 0.0089 |
| Qwen3.8-Flash-Next, documentation | 0.0155 | 0.0136 |

Of the 1,230 positions whose likeliest token the GPU alone puts 0.1 or more
ahead of the next, 33 change it under the split and 30 under the other cut.

### Tests of the split

`make test-engine-cpu` runs
`ane-ffn-calibration`, the fit, the choice, the least chunk, a calibration's
line of text and the breaker on timings it is given, also under the sanitizers,
`ane-ffn-breaker`, the breaker on commands Macs timed, healthy and beside
another client, the pause and probe, the late party of a stalled buffer and a
command that shared the GPU, also under the sanitizers,
and `ane-split-startup`, each outcome of a start on a model it plays, a
remembered calibration and one whose fit at the units it chose moves them among
them, the automatic context, the same in each
where the split may run, and a relaunch's, which holds the first engine's
context where a calibration made anew would serve another.
`make test-engine-metal` runs `ane-ffn`: its kernels
against CPU references for every image format under shader
validation, then, without it, the split's memory and its output against the GPU
alone, the functions a split's shares give its program, a command of 127
evaluations and one of 128, which commit() refuses, a command whose submission
throws, which starts none of its evaluations, the same output once its program is unloaded and loaded again, a chunk's
rows on the GPU alone as a full chunk's, `verify()` of every function and of a
function the client's instrumented build
(`runtime/ane/ProgramInstrumentation.hpp`) binds to another's procedure, each
fault of an evaluation it injects at each layer, a program that does not load
again and evaluations slower than the GPU alone, which the breaker pauses at
the first command and stops at the probe after it, and the private
client's failures, limits, unload and load, and cache files on a small program.
`ane-mixers` checks the mixers' split in the same way: its kernels against CPU
references, every function against the GPU's projection, what it takes and
plans, and each fault. `overlap` runs whole commands of two chunks through the
serving runtime, on a small Qwen3.6 MoE and a small Qwen3.8-Flash-Next: a
prompt's bits must not depend on the prompt that takes turns with it, two chunks
of one prompt must compute what the GPU alone does up to its own rounding, and a
command whose evaluation fails must give the GPU's bits. With a model's folder
it runs the same on that model, a lead before two chunks among them; `make
test-real` does so.
`handoff` runs the event handoff against an agent the CPU plays in each way it
can fail, and `ane-program-faults` checks that an Objective-C exception and a
changed method signature fail as `std::runtime_error`. `make test-real` runs
the model runtime oracle with the GPU alone, with the GPU alone over a BF16
state (`--state-format bf16`), and with the split as a start makes it, once its
runtime has prefilled a full chunk on the GPU alone, which must not be
unavailable, and whose automatic context must be what the plan holds with the
split it runs.

## Host steps

A command can run CPU work between its GPU work. A host step
(`metal::EventStep`, `CommandGraph::host`) runs on one thread of the
backend's once the GPU has raised a shared event of its command's at the end
of all the work before it, and the backend commits the command's buffers
after it only once it returned: it reads what the GPU wrote before it and
writes Shared buffers the GPU reads after it, and it must not call the
backend. A step after a failed command buffer is skipped, and one that
throws fails its command with its message. A step's `then`, if
any, runs on the same thread once the step let the work after it go: CPU work
the GPU need not wait for, such as starting reads that would hold the GPU's
start back if they began as the step ends. It does not run after work that
threw, and must not throw: the command may have completed by then, so a
`then` that throws marks the backend unhealthy. A step's beside dispatches,
those right after it (`EventStep::beside`), run while its work runs, in a
buffer of their own after its signal, and the work after them waits for the
step (a streamed MoE layer's passes over its resident experts beside its
load; a Qwen4 verify's dispatches before its PLE layer beside the stage of its
rows, which `CommandGraph::hostBeside` adds before they are encoded). They
write nothing the work reads and use no 128-byte line, the GPU's cache line, of
the buffers the step names as its work's writes, which the backend checks as
the command is submitted: a line the GPU read while the step ran is unproven
fresh after it. So those MoE passes read the grouping's copy of the slot table,
and the passes after the load a table of their own. Only Metal's tracking of
the buffers they use orders the work after the step, and the command's end,
after them, so that work reads what they write (the MoE combine reads those
passes' outputs). A step's work may run after submitCommandAsync or wait()
threw (its encoding failed after its first buffers were committed, or the
watchdog or a shutdown gave the command up), so the work owns what it touches.

Metal fails a command buffer whose event wait is still unmet 5 s after its
queue reached the wait ("Caused GPU Timeout Error"), and with it the command
and the engine. The queue reaches a wait as the buffer that holds it is
committed, whatever GPU work runs ahead of it, and a later one once the one
before it was met (macOS 27, M5 Max and M5 Pro; a wait committed behind
4.5 s of work and met 1 s after it fails at 5.0 s). No wait spans a host
step, so a step may work longer than 5 s, as an expert load or a spilled KV
read from a slow disk does, and only the command watchdog bounds it: a
command that makes no progress for 120 s fails the engine. A Neural Engine
wait is such a wait, as is an awake step's spin (below), which waits for the
end of the decode work before its step. The backend commits the buffers
before a command's first host step as it encodes them, so the queue reaches
the command's first Neural Engine wait, unless a host step comes before it,
as the command is submitted. The work between two such waits, a layer's GPU
part with the ANE's evaluation, must end within 5 s, which the scheduler's
bounded prefill units and the split's 2 s bound on an evaluation keep with
room to spare. A prefill command's image encodes, seconds of GPU work on a
small GPU, run first as a command of their own, and the prefill command is
submitted once they have completed, so that the scheduler counts their time
apart from its rows' and Metal does not count it against its first Neural
Engine wait ([Vision](models.md#vision)).

macOS can keep a read for good, and with it the host step that waits for it.
Where a command times out between its first host step and the return of its
last, and a read of a weight file or the SSD cache has been out for half the
timeout, the failure names the oldest such read (`runtime/ReadsInFlight.hpp`).
It may be another than the step's own.

A step about as short as the GPU's wake-up can keep the GPU awake: one GPU
thread spins through it, from the end of the work before it until the CPU
ends it, so the work after it starts at once and at full clocks. The spin
sees the CPU end it only through a memory scope Metal's public headers leave
out (`runtime/metal/kernels/host_step.metal`), so it builds apart from the
metallib, into `build/host-step.metallib`, and a Metal compiler that refuses
it only warns. Before the first command with such a step, the backend checks
that the spin sees the CPU end it; without the library, or if it does not,
the steps run without the spin, with a warning. A completed command reports
each step's round trip (`HostStepTiming`).

What a step's handoff costs bounds what moving its round trip can save. On a
20-core M5 Pro (macOS 27), a buffer that waits for a shared event the buffer
before it signals starts 164 to 170 us (median) after that buffer ends, with no
CPU in the loop, and a buffer committed while the GPU waits for it starts 106
to 151 us after the commit; the same work in one chain of buffers starts 0.4 us
after the work before. Every round trip through the CPU pays at least one such
handoff, so committing a step's next buffer ahead, behind an event the CPU
signals ([#895](https://github.com/incoai/splash/issues/895)), trades one
handoff for another and saves 5 to 49 us of a step's 160 to 460 us gap: not
worth building. Removing the round trip needs the work after a step not to
depend on the CPU within the cycle.

## Residency and KV extents

Every buffer the backend allocates belongs to one residency set
(`MetalBackend::allocateBuffer`, `metal/Residency.hpp`): weights, KV extents,
state buffers and scratch alike stay wired between requests until the idle
release (`--idle-release`, 10 minutes by default) passes without a command, and
the next command wires them again. That set is never attached to the command
queue or a command buffer: Metal makes an attached set resident before every
command buffer starts, so each would wait for all of its memory first. Near the
GPU's working set limit that wait grew with the bytes in the set: with 6, 9, 10
and 12 GiB of KV extents in a queue set at 88% of the limit, a streamed
Qwen3.8-Flash-Next decode cycle (about 49 command buffers) took 10%, 37%, 2.7x
and 5.8x longer (M5 Max with 36 GB, macOS 27), while resident models, one
command buffer a cycle, paid nothing. A command makes resident only the memory
it uses, on the encoders that use it. `--idle-release off` keeps every buffer
wired, and the weight images and the prefix cache allocated unless an
[explicit release](#explicit-weights-release) gives them back, while the engine
runs; KV extents return only through the reclaims below, memory pressure and a
released engine's control passes among them. Memory returns to macOS when the engine releases it, never because macOS
compressed or dropped an idle buffer. macOS page cache, driver allocations and
other applications still affect memory pressure and swap.

A buffer a dispatch binds is resident for it; one kernels reach by address is
made resident in one of two ways. KV extents (`BufferReach::Addressed`) are
reached through GPU tables of page entries, and each table names the extents
its entries reach as it is written (`PageStorage::writeEntries`,
`MetalBackend::setTableReach`): every encoder whose dispatches bind the table
makes them resident (`useResources`), so an extent only the cache holds costs
commands nothing. A dispatch may instead list buffers in an address table
(`metal::AddressTable`, `CommandGraph::addresses`): the backend writes their GPU
addresses as it encodes the command, after the dispatch's parameters
(`setBytes`, so at most 512), and makes them resident from that dispatch to the
end of its encoder (`useResources`, for reading, or reading and writing).
An encoder declares each buffer once per usage, however many dispatches list it
or tables reach it (`EncoderResidency` in `MetalBackend.mm`).
The addresses are those of the buffers' memory when the command is encoded, so
a buffer released and restored since (which comes back at another address) is
reached where it is, and an address table that lists released memory is
refused like a binding of it. The routed experts are reached this way, the
expert store's chunks as a resident model's routed planes: a decode command
reads few of them, and in a residency set attached to the queue the 18 GiB of a
streamed 35B's chunks made every command buffer wait for all of them, a decode
cycle ten times longer. So are a batched kernel's lanes' own buffers, the GDN
decode's state cells, the draft's K/V rings, the attention's page tables, the
auxiliary states the short convolutions, the n-gram embedding and the block
indexer read and write, and the indexer's index tables: a lane table
(`ops::laneTable`) lists each lane's buffer of every set in turn, for exactly
the dispatch's lanes. An attention layer's dispatches share one table of their
command's page tables, sequence s of a dispatch reading entry
`first_sequence + s`, and a step's layers one table of its sequences'
auxiliary states, each kernel reaching its part of a state at an offset its
parameters give. Whatever an encoder makes resident brings what its bytes
reach as a table, listed or reached through another table as well as bound: a
kernel may follow an address to the entries of the table it names.

### KV extents

KV pages live in extents: ordinary shared Metal buffers of one size per pool,
between half and one and a half times 128 MiB, in which every tensor region of
each attention layer starts 64 KiB-aligned, sized to leave the fewest of the
budget's pages unused, nearest the target on a tie, and never a multiple of a
smaller size, which would leave no fewer over (`Layout::extentPagesFor`).

What one request holds beside other memory, its images or other lanes' states,
is the whole extents of its pool in the rest, and no more than the pool of any
larger budget holds in its own extents beside the same memory
(`EngineMemoryPlan::residentTokensBeside`): a larger budget may take a size that
leaves more of that rest over, yet must never hold less beside an image than a
smaller one. The comparison is among budgets whose plans keep the same parts in
memory: it does not extend across the budget at which routed experts go from
streamed to loaded whole, nor across the one from which a group's chunks run
their experts in pairs.

A page has a region for each of its slots (`Layout::pageSlots`): every layer's
without a window. A layout with a sliding window (`Layout::windowTokens`, over
the layers `windowedLayers` names) gives a page a slot for each layer no window
bounds, and a block its base unit, one such page, and its window unit, the
windowed layers on `Layout::windowUnitPages` more pages of the same size (see
[sliding windows](#sliding-windows)); a block's SSD slot holds the layers'
regions in their order (`Layout::region`), the layers no window bounds first.

Each extent has a form (`kv::PageForm`), which holds the first of a Full
extent's regions (`Layout::regions`) and then, for a layout with a block index,
their index plane: a Full extent every layer's; an Index extent none, only the
plane, for pages whose K/V is on the SSD, and only a pool that spills allocates
one. The kernels reach a Full page through a real page table entry; an Index
page's is absent. A page moves to another form, its references with it, when its
K/V leaves memory or comes back (`KvPool::movePages`), and the copy takes what
both forms hold.

The pool allocates an extent when it needs one of its pages. When it is built it
allocates the runway, the extents of the first 64 pages, which startup warmup
holds and runs on; nothing but the pool allocates or releases an extent. An
extent whose last page is free stays allocated until a reclaim releases it, at
once and only between commands: memory pressure, an admission the budget denies,
a released engine's control pass, the publication of a replay point in use or a
junction, or startup cleanup.

Kernels reach a page through the GPU address in its request's page table, so no
command binds KV; each table names the extents of its pages, which the encoders
that bind it make resident (`PageStorage::writeEntries`). The host reaches the same memory
(`PageStorage::spans`), which is how the disk tier moves pages.

### Extents a reclaim releases

A reclaim returns free pages before it evicts anything: an empty extent as it
is, and the free pages scattered over the others of its form as soon as they
cover the extent of that form that holds the fewest pages, whose pages the pool
copies to them (`KvPool::compactExtent`): a Full extent before an Index one,
unless the reclaim needs the memory of one form, as a shortfall of Index pages
needs Full memory. The blocks and requests on those pages follow them, a page a
disk transfer reads or writes stays where it is (a window part's read into a
lane's unit keeps its block's base page in place too, whose extent the read
reaches), and a pass that evicts everything copies only what is left afterwards.
Every extent a pass empties is released, except that the host's pass short of
critical pressure, a pool's growth, optional work and startup cleanup keep one
empty extent as the runway the next request starts from, and a pool that spills
keeps, under critical pressure too, an extent's worth of free Index pages, which
spilling draws on first, so that a page spills at the memory wall.

A Spill lane's pages stay Full once their copies land, until a claim releases
them (`Cache::releasePages`, [below](#memory-rules)); under `--kv-spill always`
they move as their copies land (`Cache::spillWritten`). Either moves pages a
runway at a time: the Full extents each runway's moves empty leave before the
runway refills, and the refill passes the engine's limit and the host at every
pressure level when the bytes those extents released cover it
(`MemoryGovernor::Scope`, open for the allocation the moves run in); a Full
extent returns 17 times an Index one's bytes on Qwen3.8-Flash-Next. A release
for a claim's bytes releases every one, the Full pages left first gathered in
the fewest extents, so that each runway's moves pay for the next
(`SpilledExtents::Released`). One for a claim's Full pages in place leaves the
runway an extent of free Index pages, or moves an extent of pages more, as for
bytes, whose emptied Full extent refills it (`Cache::inPlaceMoves`), or moves
none: at a wall whose room holds no Index extent nothing else refills a runway
left short, and short of an extent of free Index pages no release for bytes can
start (`Cache::releaseMoves`). A claim that counts such a release keeps the free
Index pages it moves into and the runway past them from its reclaims
(`Engine::EngineVictims::movesInto`): released for the claim's bytes first, they
left the release only the runway, and a lone lane at the wall ended at its
length. Under `--kv-spill always` the moves as copies land release every one
under critical pressure (`Engine::landedExtents`).

### Extents in `/status`

`/status` reports under `kv` the pages of allocated extents (`pages_allocated`),
those requests and the cache hold (`pages_active`, `pages_cache`) and those
nothing holds (`pages_free`), the extents of the pages requests hold and their
bytes (`extents_active`, `active_bytes`), the bytes allocated and the bytes
of empty extents (`allocated_bytes`, `reclaimable_bytes`), the extents allocated and released
(`extent_allocations`, `extent_releases`) and those emptied by moving pages
(`extent_compactions`, `pages_moved`), and the longest allocation, release and
emptying of one (`extent_allocate_max_ms`, `extent_release_max_ms`,
`extent_compact_max_ms`); the last includes re-pointing the cached blocks and
requests on the moved pages. The counts and the longest allocation include the
runway allocated at startup, before serving begins; how long a whole pass holds
the loop shows in `loop.max_tick_ms`. `allocated_bytes` is the high-water mark
of the whole extents the lanes' pages came from, not the bytes of the tokens
they hold: an extent stays allocated once its pages are free until a reclaim
releases it, so what a request adds to it is the extents it took beyond the free
pages already there. A token costs the model's KV width (16,896 bytes on
Inkling-2-Mini with INT8 KV), which the held pages (`pages_allocated` less
`pages_free`, at `memory_plan.model.kv_page_bytes` each) show as they grow.

## Admission and eviction

`/status.admission` distinguishes memory and concurrency waits, counts the
starts the scheduler wanted that the latest admission pass held back, untried,
behind one refused memory or the SSD cache's room for its KV
(`held_behind_refusal`; during recovery also the suspended requests held back
behind a refused resume or start) and those waiting for a disk restore
(`restoring`), reports suspended requests, recovery draining and the oldest
current wait age, which for a refused request runs from when its wait began.
`stalled_wait_ms` is how far into the resource wait limit the request furthest
into it is, a lane in service refused growth included: the time since its wait
began or a lane ahead of it last worked, whichever is later. A wait behind
work in progress keeps restarting it, so it stays short while
`oldest_wait_ms` grows; at the limit the request fails.
`held_behind_refusal` is usually 0: the scheduler leaves out the starts a
refused prompt leads unless their command ends their prompts. Memory
transitions also appear in the console.

### Memory claims

Every allocation is made for a claim on the memory ledger (`MemoryLedger`),
and every refusal, whoever is refused, goes through one rule
(`MemoryLedger::free`): a claim's class, one fixed order and the host's
headroom decide what it gets. The class says how the host judges a claim and
what it may take:

| Class | Claims |
| --- | --- |
| `Floor` | What serving needs at all: the start's allocations, under one claim from the governor's construction until serving begins, and the weights' restore after an idle release while requests wait |
| `InService` | A request in service: its KV growth, the hot block cache floor it reads, its history staging, its replay point |
| `Start` | A request's admission beside lanes in service |
| `Optional` | Memory the work can go without: the KV a prefill command takes past its first state boundary, which the host judges as the lane's growth, and a junction's or a checkpoint's buffers |
| `Growth` | A pool growing back toward its cap |
| `Host` | The control pass's claim for the rest of the Mac |

A claim either can wait for memory a transfer returns (`CanWait`) or needs it
now (`Immediate`): optional work, the collection of
landed copies, a pool's growth, the weights' restore and the host's claim
under critical pressure are immediate. Claims are ranked, the higher first: priority,
then, once a request has waited for memory (its start or resume refused it, or
its lane yielded it), that request and every one submitted before it in
arrival order, ahead of every later one; then a decoding lane before a prefill
one, then more completed work, then the earlier arrival (`ClaimRank`, the
order in which lanes yield, reversed). So the first yield costs the least
work, and a request that has waited yields only to work ahead of it, which
ends: none waits behind requests sent after it, and two that each need most
of the memory take each other's cache once a turn, not at every retry. Its
wait for memory then lasts as long as that work, past the resource wait's
limit, which the work's progress restarts ([resource waits](#resource-waits)):
`/status` reports the whole wait (`memory_governor.claims.oldest_ms`) and
the part with nothing ahead progressing (`admission.stalled_wait_ms`), which
alone the serving benchmark's G9 bounds, at 30 s. A
claim that waits holds what it lacks against every claim ranked below it:
their admissions leave that room, and those free pages of its form, free, so
memory that lands goes to the highest-ranked waiter first, and claims ranked
above it are not held back. It holds the room from its first refusal that
waited, for the resource wait's limit, and only while it is retried;
meanwhile a lane below it leaves a command where it would take what is held,
waiting with its own KV rather than yielding it, ends one at a state boundary
past which it would, and runs within what it holds. Its attempt, what it then
lacks and whether it waits go by one count of the pages held
(`MemoryGovernor::heldPages`), whichever of the engine's limit and the host
leaves less room. Within one priority one claim holds room out of that order:
a decoding lane's KV growth holds room ahead of prefill and starts, whatever
arrived first, and they hold none against it
(`MemoryLedger::heldBytes`). A pending
need keeps its own place while the same lane retries a different allocation.
For example, checking KV again does not promote a wait for the hot block cache.
A stream
stalls while its growth waits, where a prompt or a start only waits a little
longer: behind the waiting chunks of a cold prompt that had waited for memory,
and so ranked above every later lane, three streams on the 48 GB Mac at a
26 GB limit each waited 17-20 s, a whole 16K prefill, in one gap. So a request
that has waited may wait for the growth of a lane sent after it, which the
lane's next pages end, though it never yields to one: the order in which
lanes yield is the rank's. `/status` reports the waiting claims and the bytes
transfers will return under `memory_governor.claims` and `owed`, and each account of the
ledger under `memory_governor.accounts`.

The host's rule weighs each claim against the host's headroom: its spare
memory beyond a reserve of 7% of the Mac's memory (2 to 7 GiB), counting the
free, file-backed and purgeable pages and half of what compressing the other
anonymous pages would free at the compressor's present ratio, at most a
quarter of them. An allocation needs macOS's normal pressure and leaves a 1 GiB
margin of headroom, a pool's growth besides it what the lanes in service are
projected to grow into. A request in service grows past both, short of critical
pressure, once nothing in place meets its refusal: the governor exempts that
allocation's retries from both (`MemoryGovernor::free`), since waiting would
stall work in service; so does the KV a prefill command takes past its first state
boundary, which the lane's next command would take anyway. A `Floor` claim
passes short of critical pressure while the memory that is not wired exceeds
it by the reserve a start keeps (below): swapping makes room beside other
applications, however much they hold, but not beside a second server or another
GPU program, whose memory is wired (`HostMemory::swappable`). Critical pressure
refuses every claim. One allocation passes every rule, critical pressure and the
engine's limit too: one no larger than what its claim's work has given back
since its scope opened, as the charge does not rise (`MemoryGovernor::Scope`).
A finished lane's reply takes the copy of its state so, from its lane's cell.
The engine's start passes as a `Floor` claim does, beside a reserve of a tenth
of a small Mac's memory and 2 GiB of a larger one: what it allocates, the KV
runway, arenas and warmup included, is memory a request in service needs
until serving begins (`/status`: `memory_governor.host_available_bytes`, what
macOS can give without swapping, and `host_reserve_bytes`; the spare memory and
its reserve are `host_spare_bytes` and `host_spare_reserve_bytes`, and
`host_headroom_bytes` is the room above them). The weights are checked against
it as a whole before they load, then every allocation and command of the start,
an allocation with its own bytes, since one buffer can hold an expert store's
whole floor. The pages are counted by macOS's live counters
(`vm.page_free_count` and its kin): `host_statistics64` answers a process with
a copy up to a second old, in which a load writes gigabytes.

### Memory rules

**Take order** (`MemoryLedger::Order`, `runtime/engine/MemoryLedger.cpp`).
Every claim walks one order. A unit the claim's rights (`TakeRights`) do not
take is skipped, not a stop:

1. Idle state buffers beyond those the next lane starts from, and those
   too under macOS's critical pressure. A lone lane retrying a host-refused
   KV claim in place under warning leaves the idle buffers while its bytes
   fit. Qwen's pool keeps a lane's buffers
   for the next start only while no lane is in service: beside one that is,
   whose own the next start takes once it ends, it keeps none, since a lane's
   cells serve no cached state (after two concurrent chats at a 22 GB limit
   another lane's kept beside one in service left 22 cached 4K-token chats
   where 24 fit). Once the engine has held no request for 10 s
   (`WriteBehind::kDelayMilliseconds`, past which the cache takes a
   conversation as paused), its control pass gives back every idle buffer
   beyond a lane's, as the start does (`Engine::collectLandings`): a burst's
   next turns, which follow its replies by a tool's run or a reader's, start
   from its lanes' buffers, and once its conversations pause the host has them
   back, not at the idle release. The period has no option of its own: a
   shorter one would give back the buffers of conversations the cache takes as
   going on, a longer one keep them for conversations it takes as paused.
2. The chunks lent to the expert store, for every claim that takes a unit; then
   cached units that free memory now (copied, dead or needing no write, a
   reply's opportunistic state and history that leaves unwritten among them),
   in the cache's one order (`Cache::walkFor`).
3. Caches the model rebuilds on use: the vision encoder's scratch, images'
   encoded rows, idle history staging, the SSD cache's state staging once
   its tier takes no cache write for long, and the hot block cache while no
   lane reads above its floor.
4. Cached units that need a write: the state the idle staging buffer writes,
   whose RAM frees at once, for any claim; what frees only once its write
   lands (a KV page, and a state while the tier holds no staging buffer), for
   a claim that can wait.
5. The command between its passes; then the Spill lanes' pages whose
   copies landed, released to the index form, each costing its lane the
   reads of the blocks it releases, the lowest-ranked lane first, and for a
   claim that waits those whose copies land
   ([releases](#memory-rules)); then the claimant's own conversion to Spill.
6. Pool units above their floors: the expert store's chunks, top chunk first,
   and the hot block cache's extents while a lane reads above its floor.
7. Units another request uses.
8. The pooled state buffers the next lane starts from, whose start then
   allocates them again, for in-service KV that can wait: the memory plan
   sizes the context for one lane beside its own state, not beside a next
   lane's buffers, so a lane alone reaches it and a lone restore takes its
   whole chain. A need of state buffers and the model's other memory keep
   them.
9. The engine: it waits for copies in flight that cover the need. Else, when
   the growth of no lane of a command fits, the lane that yields first is
   suspended; while others of the command fit, a refused lane waits for them,
   resident. A lane alone that the host refuses gives its memory back so too,
   but in its replay it waits, resident, or it might replay without end. Any
   other lane alone, or a start with no lane in service, waits while its
   claim takes something ([below](#what-a-refused-claim-takes)) or any write
   is in flight, or where
   its attempt was refused after `free()` met its need, retrying at the
   resource wait's pace with a count afresh, and fails with
   `capacity_exhausted` only once nothing else holds memory it could get: no
   other request's KV or state in memory, no cached unit it may take, no write
   in flight, and the store at its floor (`Engine::judge`). A request with
   its KV in memory whose cached prefix holds its images fails so with the
   prefix left cached where the images would not fit beside its KV without
   it (`Engine::imagesRefusal`), since letting the prefix go would not let it
   start. The resource wait bounds the retries (`resource_timeout`).

Once a unit the claim reached waits for a transfer, it takes nothing past
step 4.

**Who takes what**, derived in one function (`takeRights`) whose `TakeRights`
every source of units reads (`MemoryLedger::Order`, `Cache::walkFor`):

| Claimant | Cache that frees now | Cache that frees once its write lands | Rebuilt caches | Pass command, own conversion | Lanes' landed pages | Pools above their floors | Resume point | Queued chains | In use | Next lane's buffers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `InService`, can wait | yes | yes | yes | yes | its own, and its priority's or lower | yes | yes | yes | where it reaches them | last, for KV |
| `InService`, immediate | yes | no | yes | no | no | no | yes | yes | no | no |
| `Start`, can wait | yes | yes | yes | no | its priority's or lower | no | yes | yes | no | no |
| `Start`, immediate exchange | yes | after write-ahead lands | yes | no | no | projected growth only, subject to lane priority | yes | no | no | no |
| `Optional` of a request | yes | no | yes | no | no | no | yes | no | no | no |
| `Optional` KV its lane takes anyway (`laneNeeds`) | yes | no | yes | no | its own | no | yes | no | no | no |
| `Optional` of the engine's own, of no request | no | no | no | no | no | no | no | no | no | no |
| `Growth` | yes | no | no | no | no | no | no | no | no | no |
| `Host` with a deficit | yes | yes | yes | no | every lane's under warning pressure; none at normal | no | while a start it refused waits | while a start it refused waits | no | no |
| `Host` of a released engine | yes | yes | yes | no | none: no lane runs | no | yes | yes | no | no |
| `Host` under critical pressure | yes | no | yes | no | every lane's | yes | yes | yes | yes | first |
| A need the host refused | in place | no | yes | no | its own, in place | no | as its class | as its class | no | no |

When the host refuses a new state buffer, a Resident start can return
memory in exchange for one retry (`Engine::startExchange`). The host
must be measurable and below critical pressure. Immediate releases must
cover any host deficit, the buffer and all projected lane growth,
including verification scratch. The engine sets aside the host deficit,
new KV extents and prompt replay state, and the retry may take the rest of what
was released. The deficit counts what the host lacks of its spare reserve too,
so one exchange pays all of it. The host's counters show a Metal buffer's
release 30 to 420 ms late (512 MiB, M4 and M6): until they do, what an exchange
or a host pass returned counts as returned (`MemoryGovernor::unseenBytes`), as a
pool's growth counts as grown, each for no longer than the settle second after
it (`kHostSettleMilliseconds`), so that nothing is paid twice.

The exchange can use copied pages and states, dead leaves and opportunistic
reply states. It can also shrink the expert store above its floor if no
higher-priority lane is running. If these sources fall short, the exchange takes
nothing. With no host deficit, the engine starts writes for the remaining
shortfall, oldest eligible leaves first (`MemoryGovernor::exchangePrepayment`,
`Cache::writeAhead`). The start is short meanwhile, as any refused start:
counted in the host's deficit, holding nothing, and retried as the writes land,
when their pages and the copied pages above them free at once. Leaves dropped
instead would cost conversations between two turns, which no request names until
the next turn arrives, their newest KV: on a 24 GB M6 mini, 32 agent
conversations on Qwen3.6-35B-A3B so lost the last 1,000 tokens of 83 of 352
turns, each to save a write of about 10 MiB that lands in milliseconds. A leaf
the tier cannot write goes as for any claim.

For a sliding window, admission counts every projected block with its
window unit. Without a writable SSD tier, a request with no restored
prefix pays up front for every base page and the window units its lane
can hold at once (`kvWindowFloorBlocks`). Earlier units can be reused as
the window advances. A writable tier keeps the full charge even when its
write budget is spent. The budget can refill during the request, and
writes can then hold units beyond the window. Restores can require
rebuilding a shared tail. They and the other lanes keep the full charge.

A Resident start that takes all its buffers from the pool still needs KV
(`Engine::pooledStartFitsElseWritesAhead`). Under pressure it waits if the
host cannot be measured or reports critical pressure. Otherwise the engine
checks the pages and buffers available now, even if a cancellation just
returned them.

- The lane can start even with a host deficit if its projected tokens fit
  in pages already held or free, it needs no new replay state, and it adds
  no KV extent beside the lanes in service.
- With no deficit, a lane restoring a cached prompt can start if it needs
  no new prompt replay state and has pages through its first verification.
  Later decode steps can grow as work in service.
- Other pooled starts wait for the deficit to clear and for immediately
  reclaimable cache to cover the projected growth of all lanes.

The deficit includes the 1 GiB margin and what the host refused other
waiting claims. These checks govern additional lanes. When a lane ends or
yields to higher priority work, the next request running alone can grow
under the in-service rule.

Under critical pressure every claim that takes units takes the next lane's buffers
first, with the idle ones, and the empty extent the next request starts from,
never the Index runway. The host reaches the lanes' landed pages whenever
macOS's pressure is above normal: under warning its pass for its deficit
releases them, the lowest-ranked lane's first, as its pass under critical
pressure does, which gives the host what a lane gave back as its copies landed
before lanes kept their pages; at normal pressure its deficit leaves them Full.

The KV past a prefill command's first boundary is the `Optional` claim its lane
takes anyway (`ClaimSpec::laneNeeds`): refused, it cuts the command there, and
the lane's next command takes that KV, releasing the lane's landed pages. So it
releases its own lane's pages itself: a cut costs the command's fixed work
again, on Qwen3.8-Flash-Next a pass of the routed experts, which stream, and 14
cuts made a 237K-token prompt past the memory wall 8% slower to its first token.

The resume point is the newest ordinary state in RAM (`StateCache::resumePoint`),
the one a conversation's next turn most likely resumes from; the chains queued
requests will restore are of certain reuse too. Only the KV of the lanes in
service is never taken: every other claim takes certain reuse in its recency
order, starts and the host's pass among them, but a pool's growth, which takes
none, and optional work and immediate exchanges, which take the resume
point alone. Kept from starts
and the host's pass, queued chains made sessions arriving together take turns
(#758). The host's own pass takes certain reuse only while a start it refused
waits, or at critical pressure: a pass for its margin alone, which other
applications' growth asks for, keeps it with the SSD cache or without, so an
idle conversation's next turn finds it in RAM. An engine whose weights are
released, by the idle release or `POST /v1/memory/release`, keeps nothing for
that turn, which waits longer for its weights than a restore from the SSD cache
takes (8.5 s for Qwen3.8-27B at Q8_0): while it holds no request, each control
pass is the host's pass for the whole cache, certain reuse too
(`MemoryGovernor::setReleased`), repeated as its writes land, so an idle engine
gives back its cache as well as its weights. Every state a reclaim takes
from RAM, but a reply's opportunistic state
(below), is written to the SSD cache first while the tier takes the write, with
the KV it restores through, so a resume point or a queued chain that goes keeps
its SSD copy: its turn starts with a restore read rather than a prefill. With
no SSD cache it is dropped and prefilled again.

The engine's own optional work (the Index runway's refill with no Spill lane in
service) takes no unit at all: its rights are the
narrowest, `TakeRights{}`, which take only the idle state buffers and what
lands, and its count walks no source. The pass command goes only to work that
supersedes it, a conversion only to its own lane's KV growth, and a claim never
releases a lane of a higher priority than its own. A claim below the priority of
a lane in service takes no pool's units, rebuilt or above a floor. A `Floor`
claim, the start's or a weights restore's, takes nothing: it is a class of the
host's rule only (`MemoryGovernor::HostRule::admits`).

**Whole or streamed** (`planParts` in
`runtime/engine/StreamedMemoryPlan.cpp`). Under auto, the routed experts load
whole only where the budget leaves the floors, all of them, the KV allowance
and the PLE table's share, and otherwise stream through what those leave. The
PLE table streams through what the allowance leaves, up to its share, however
much the budget holds, and loads whole only where it is no larger than its
share and the budget holds it beside the allowance. Its rows leave the
room of one cached state beside the allowance, 19.6 MiB on Qwen3.6-35B-A3B:
the row cache never shrinks, so on a tight budget a request that filled its KV
would leave no point to resume from, and the same prompt sent again would be
read whole. What the experts take above their smallest store counts as that
room while it holds the state: a lane's KV takes their chunks back, or, where
the run spills and they keep them, the SSD cache takes the state from the lane
(`Runtime::snapshotToDisk`). A table that fits whole or was given a size leaves
no room. The
allowance is the KV of the first 64K tokens, or of the model's window where
that is less, with their speculative rows, in the whole extents one request's
capacity takes; `--max-context` replaces it where set, a spill-capable
target's up to 64K. A larger budget therefore never serves a shorter context
([memory and context](server.md#memory-and-context)).

**Store floor and regrowth** (`StreamedMemoryPlan`, `MemoryLedger::grow`). The
expert store's floor is all the plan charges it where the run can spill (a
block-sparse target with an SSD cache that takes writes), else 0.85 of its
slots; `--expert-memory` sets it exactly. Above that floor a run that can spill
lends the store its spill floors, up to a store of every expert, staging
included. A store that holds them all (`ExpertStore::whole`) changes only
between commands, so a command encoded then takes no loads. The floors stand
idle until a request's KV spills
(`PoolState::lent`): a claim takes them back before any cached unit, and they
return only to free room, so under the engine's limit neither a request nor a
cached reply has less than if they had stayed free. The stores are sized before
the start knows whether the run spills, and one lent the floors of a spill the
final plan does not make keeps them on the same terms. No claim takes the store
below its floor.
After the host's pass a pool grows one unit, an elastic store chunk of about 1
GiB, or an eighth of what is lent where that is less, once 30 s have passed
since its last try and since a request's claim went unmet or took a pool unit
not lent, the pass command, a release, a conversion or a unit in use
(`MemoryLedger::free`). Nothing grows while a request's claim waits. The unit
goes first into free room beyond the waiting claims' holds and the lanes'
projected growth, then, but for a lent one, takes by the `Growth` row. A unit
the cache pays for whole needs only no critical pressure and no host deficit: it
returns the host nothing, and a host short of memory takes those cache units
itself. One that needs free room needs normal pressure and the margin
(`MemoryGovernor::growthHost`). A lent one needs the room of another beside it,
free under the engine's limit too, which it leaves for a finished lane's
reply, whose claim takes no unit, and a host not short for five minutes: beside
a program whose memory comes and goes it would be taken back each time. Nothing
is taken before the host admits it.
The Index extent spilling refills needs neither when the Full extents its moves
released cover it (`MemoryGovernor::Scope`): they returned more than it takes
back, and the refill is what lets the moves go on returning memory.

**Placement** (`Engine::placement`, `runtime/engine/EngineMemory.cpp`). A
start's projection is its tokens plus up to 4096 output tokens. It runs
Resident when that fits its dense history or costs no more than Spill's peak
(its floors and the larger of its history staging and its hot block floor);
else Resident when what a `Start` claim may take covers its Resident KV, the
buffers its lane takes that the pool lacks and the lanes' projected growth
(`Engine::residentRoom`), as the memory plan counts one request
(`ContextBounds::resident`), not the states its prefill captures, which take
buffers only where memory has them; else Spill. A Spill start the SSD cache
cannot take (closed, its write budget spent, or its room short of the
projection) goes on in memory only where its projection fits one request's
resident context (`Engine::inMemory`). There it starts Resident where the claim its admission makes covers its Resident
KV now, as placement prices it. Beside another lane in service that claim
is a `Start`'s, whose test placed it Spill unless every request spills;
short of it the start waits for memory, and a lane of a lower priority yields
to it only while every lane in service is of a lower priority, when each
suspension brings it closer to alone (`Engine::waitForResources`). Alone it is
`InService`, as its
lane's growth is, which takes the pooled buffers the next lane starts from
too, and short of the projection the KV it covers bounds the output, as the
quota bounds a Spill start's, where it holds the prompt and a token past it
with the 7 rows past that its decode step verifies (`Cache::growthPages`).
Otherwise one the tier refuses is refused, and one whose room is short takes
the SSD cache's bound on its output or waits for its quota as a Spill start
does, and is otherwise refused at its start rather than fail partway through
its prefill. The refusal names what the SSD cache has for it and, within the
resident context, what memory has for its least start
(`Engine::memoryShortfall`, as `capacity_exhausted` names memory). The lanes' projected growth (`Engine::laneDemand`) is each lane's
KV up to its projection and what the lanes that hold Index pages still lack
to read it: their hot block floors, and in prefill their history's staging
through the next command. One rule prices a hot block floor in both
(`KvBlockCache::lanesShortfallBytes`): the floors lacked count once for all
lanes, in whole extents, and extents no lane reads above the floors are a
rebuilt cache, not a lane's floor. A Spill lane's KV grows as its floor does,
but the pages of its next prefill command, as many rows as one command holds
within its prompt (`Engine::nextCommandPages`), count Full, as a Resident
lane's growth does, and its floor grows from their end: the command writes
its rows to Full pages, which no release returns until their copies land.
Priced at the floor, a 225-page command right after a start placed Resident
beside the lane took the room the start counted, and the start converted
itself to Spill in its prefill. A decode step adds a page as its tail window
lets go of one whose copy landed long since, which keeps the floor's count.

**Self-conversion** (`Engine::EngineVictims::conversions`). On a target whose
run can spill, a Resident lane, decoding or between the commands of its
prefill, whose own KV growth the engine's limit refuses converts itself to
Spill when its eligible pages (`Cache::convertiblePages`) times a Full page
less an Index page, less the first lane's hot block floor
(`Model::hotFloorBytes`), cover the missing bytes: about 62K tokens on
Qwen3.8-Flash-Next. It needs the SSD cache's quota for its pages and a free
page in the Index runway, an extent kept while spilling is possible
(`Engine::spillLanded`). The conversion's take then releases its pages as a
Spill lane's (below, `Engine::EngineVictims::take`): at once those whose copies
landed, a chain it restored or the copies written ahead, so the lane runs in
the command it converts for; its claim waits only for the copies its
conversion starts, and releases those pages as they land, which a decoding
lane's next prefill unit waits for up to the time of a unit ([prefill and
decode scheduling](#prefill-and-decode-scheduling)). Waiting for the
claim's retry instead, a decoding lane beside a prefill in passes lost the
decode command after a pass and its gap held two passes, 1,066 ms against the
838 ms of one pass and a decode command in engine-sim's Studio churn, where
the cache had copied every page of its history. It then follows the Spill
rules ([KV on the SSD](server.md#kv-on-the-ssd)): a prefill goes on as a
Spill lane's, its later commands planned in that shape. No other claim
converts a lane.

**Releases** (`Engine::EngineVictims::releases`, `Cache::releasePages`). A Spill
lane writes each committed page to the SSD cache and keeps it Full, so it
decodes on its pages in memory while memory lasts. A claim the take order
reaches with nothing cheaper left releases a lane's oldest pages whose copies
landed, past its dense history and short of its tail window, to the index form,
in prefill or in decode, with no write and no wait: between commands, never a
lane restoring or ended, nor one between its passes but for work that abandons
its command, which the release then gives up first, and never one of a higher priority
than the claimant's (the table's lanes' landed pages). Requests on one prefix
share its pages, so a page moves only where the claim releases every lane that
holds it, and never one of the chain a Resident start restores until it holds
it: a Resident lane reads its history Full, and both the start's placement
(`VictimQuery::kept`) and its own claims count that chain, its admission
probe's, as its own, in place. A release gives Index pages to every lane that
holds its oldest page, and so every later one. A need of bytes releases what the
claim lacks still and the first reads of those lanes beside it, for each that
holds no Index page yet its floor of the hot block cache in decode or its
history's staging in prefill (`Engine::readsShortfall`), in whole extents of
pages, whose Full extents then leave and whose bytes refill the Index runway: a
page frees its Full bytes less its Index page's, so a growth's 108.5 MB extent
and a prefill's 40 MB of staging release 512 pages, two extents, on
Qwen3.8-Flash-Next. Its take gives the claim what it frees net of those reads,
as its count does: taken gross, a claim of two lanes' releases kept a hot block
floor less for each than it counted. Where the lane's pages run short of a
whole extent, free Full pages in occupied extents can complete it. The
count excludes pages the claim itself needs and pages already counted
toward an extent the cache can reclaim or demote (`Cache::releaseCount`).
For example, 511 releasable pages beside 3 free pages cover the hot block
floor of a lane on a finished lane's prefix.

Cache reclaim and lane release can move different pages but still need
the same extents. If transfers pin two of five occupied extents and the
cache can empty one of the other three, the lane can empty at most two.
It moves pages only where the runway's
first moves empty a Full extent, and only as many extents of them as compaction
can empty, since a page in transfer pins its extent (`Cache::releaseMoves`):
past that they would cost the lanes their reads, and the runway's refill
memory, and free nothing. A need of Full pages first moves the pages it lacks
in place, where the reads of those lanes lack nothing more, as where they hold
Index pages, since what it frees is not sized for a floor or staging: into free
Index pages where those hold them and the runway beside them; else with an
extent of pages more, released as for bytes past the claim's pages, whose
emptied Full extent refills the runway (`Cache::inPlaceMoves`); else none: a
lane whose release cannot empty an extent more moves none. It comes
before the lane's release for bytes, which moves more pages and could take
those it needs yet leave the claim short of its Full extent. It also comes
before the releases for bytes of the lanes ranked below it where those fall
short of the claim together: they would use up the free Index pages it moves
into. Where they cover the claim, the rank order stands. A need the host
refused lacks no bytes: it takes only its own lane's pages, in place. A claim
that waits for writes waits for a lane's pages whose copies land, which it
releases once they have. A count of the releases for bytes, placement's among
them, adds up what their takes in turn free as the copies stand: each moves its
lane's oldest pages, so a lane's release counts only the pages and first reads
those before it leave, its extents completed beside the free pages they leave,
and a page several lanes share, like each lane's first reads, counts once, for
the first release that moves it (`ReleaseCount`).
Counted for each lane alone, two lanes on one conversation, of 3,000 pages and
of those and 1,000 more, gave a start 307 MB more than their takes free. Copies
that land before the takes can lower the count, since a lane's landed pages
then join, in its whole extents, shared pages a later lane's release counted:
by an extent of pages, 102 MB, for two lanes on a 2,433-page prefix, of 769 and
897 pages more, the shorter one's copies landing. A pass over the take order
counts the releases once, not once a unit. Under `--kv-spill always` the pages
leave as their copies land instead (`Engine::spillLanded`), and their landings
count as memory on its way back. `/status` counts the releases that freed what
they were for and their pages (`kv_spill.releases`, `released_pages`).

**A lone prefill at the limit** (`Engine::refuse`). Refused memory with
no other lane, write or restore to wait for, a prompt goes on in commands of
half the pages where what they write gives memory back: its images', once
their last rows are written, or KV that the SSD cache takes. Any other prompt
fails there, as its end needs no less KV than the command refused. The width
that ran is kept and doubled for the next command
(`Request::fittingRows`): from 32 rows a command is back at 4,096 after seven.
Tried anew at the full width each tick, a prompt could be refused the same
command until its resource wait ended, in a test one of 178 pages at 17 MiB
that completes at 16 and at 18. Nothing asks first whether the prompt's end
fits. A prompt that never reaches it prefills in vain, but one completes whose
images, or another application, give memory back meanwhile: judged at the first
refusal, 42 of 147 image prompts that complete failed in a test, and 8 more of
5,290 requests in random conversations whose memory limit moves.

**Hot block cache** (`HotBlocksPool`, `runtime/model/ModelPools.hpp`). The
floor, 8,192 slots a layer for each decoding lane that holds one and 4,096 more,
in whole extents, is taken all or none as a lane holding Index pages decodes
(`KvBlockCache::reserveLane`). The cache grows toward `--sparse-kv-memory` only
while a lane holds a floor, and is a rebuilt cache while no lane reads above the
floor (`KvBlockCache::readsAboveFloor`). A lane's floor is no unit any claim
takes: it goes only with its lane (`KvBlockCache::releaseLane`).

**Host passes** (`MemoryGovernor::controlPass`). A pass that took something
waits a settle second (1 s) before the next. With a deficit, a headroom below
the 1 GiB margin plus what host-refused requests wait to retry, less what
transfers return and what the engine returned that the host's counters do not
show yet (`HostRule::deficitBytes`), the host takes up to the smaller of the
margin and the deficit, by the `Host` with a deficit row. Without a
deficit it takes nothing, under macOS's warning too; the warning still holds
back elective admission and growth into free room. Under critical pressure
one immediate host claim each settle second takes up to the margin plus what
refused requests wait to retry, in the take order (`MemoryGovernor::hostPass`).

**Admission** (`Engine::admitQueued`, `runtime/engine/Engine.cpp`). Admission
walks the starts the scheduler wants this round in its lead order
(`Scheduler::prefillAdmissionOrder`) and stops at one that is refused or backs
off from a refusal: the wanted starts after it that compete for what it was
refused are held, not tried, so the lanes that finish leave it what they free.
Every start competes for memory; for the SSD cache's quota of active KV only
one that would take some of it, a Spill start's commitment or the copies on
the chain it restores that no lane holds yet (the quota counts a copy once
however many lanes hold its block, so restoring a copy a lane holds takes
none of it), and a quota refusal holds back only those
(`Engine::competesForQuota`). A Spill start's own check counts those copies
beside its commitment (`Cache::chainCopies`), and so does its commitment
(`Cache::commitSpill`); a copy a reclaim writes for a block of its chain
before the restore holds it returns that block's page of the commitment. A
Spill resume holds again the copies it let go when suspended, and needs room
for them the same way: it waits while only the room is short of
`held / pageTokens + 1` pages less the copies other requests hold, and ends at
its length where the limit itself cannot hold them. Held copies plus
commitments stay within the active limit on these paths, the Spill admission,
commitment and resume; Resident restores and publications add held copies
without a check, by design, and the newest Spill lane's commitment then gives
way (`Cache::fitDiskLimit`).
A refused start the scheduler does not want waits for scheduling: it holds
back nothing, its claim holds no room and its wait's limit stops; it keeps its
wait's age and its refusal. Aging bounds how long younger prompts lead a
refused start ([below](#prefill-and-decode-scheduling)); while a lane
submitted before it, or one admitted ahead of it that competes for what it
was refused, works, its wait's limit restarts
([resource waits](#resource-waits)). A refused resume holds back the
later resumes.

### What a refused claim takes

A refused claim lacks what it asked beyond the free room, plus the room
claims ranked above it hold. The ledger first gives back what costs nothing,
the idle state buffers. A claim that can wait then waits when what is landing
meets its need: the transfers in flight and the copies its own lanes owe.
Otherwise the ledger walks the take order ([above](#memory-rules)), which
takes what costs least first: a cached unit costs a prefill only if a request
comes back for it, a rebuilt cache its rebuild, a write its SSD bandwidth and
the wait for it, a store chunk SSD reads for as long as it stays away, and a
unit in use its request's prompt again. Inside the cache's one order
([below](#replay-points-and-checkpoints)), a claim that can wait takes the
units that free now past an uncopied one before it waits for that unit's
write, which stays at the head for copies ahead of need to make.

Reclaim writes every state it evicts to the SSD cache, checkpoints and points
a conversation went on from too, but a reply's opportunistic state, which it
drops, and the SSD cache keeps them by its own LRU.
A state's write copies it into the one staging buffer, so while no other write
holds that buffer its RAM frees at once, and with it the blocks of its chain
that already have a copy; a claim that cannot wait takes it too. What frees
only once its write lands, a state whose write waits for the staging buffer or
reads the state's own buffers, as a copy ahead does and any while the tier holds
no staging, with the KV that state sits on, or a KV leaf's demotion,
goes only to a claim that can wait, which then waits for the write in flight or
starts one; an `Immediate` claim passes over it. At critical pressure a state
only a write in place would keep goes unwritten, and at once.
A unit no tier can copy, with no SSD cache or one whose files stopped taking
writes, is dropped, and so is a state whose write the write budget or a full
quota refuses. KV whose write finds no slot, with the quota full, nothing in
it the take may give up and no transfer in flight, goes the same way once the
take reaches it, a leaf with the copies below it that need it
(`Cache::reclaimKvLeaf`).

The ledger first counts the most the order gives, taking nothing
(`MemoryLedger::bound`): each unit at what its source says it frees at most.
Unless that covers what the claim lacks, nothing is taken. Otherwise it takes
the units one at a time, each found again from the head of its source as it
stands, until what they freed now and as their transfers land covers the need
(`MemoryLedger::take`). A lone claim (`ClaimSpec::lone`), an `InService` claim
whose refusal ends its lane (a lane's start, its KV growth or its reads, never
a state it captures, which goes on without its buffers) that can wait and lacks
bytes with no other lane in service, takes them whatever the count, and waits
while it takes something: no lane yields for it, and the count adds up each unit
in whole extents of its own, so their takes can free more together. Of two
distinct prompts at the wall, the shorter, alone in decode once the other
yielded, counted its hot block floor an extent short of what the pages the other
left cached and its own release free together, 97.5 MiB, and it failed having
taken nothing. A unit whose take frees nothing is passed over: a
transfer in flight may hold it, or nothing of it is left. A claim met only by
units that land later (a write it started, a conversion's copies, a lane's pages
whose copies land) waits for them (`Pending`) and is retried as they land; one
they do not meet waits while what it reached or started lands, and is `Short`
otherwise. A refusal of KV counts the free pages of its form as its own: the
ledger never releases their extent for it, which it would only allocate again.
One that lacks pages takes them in place, and the pages its takes free there
stay with the free ones: its count, as its takes, empties no extent of its form.
A start's count credits the state buffers its units return to the model's pool,
whether the pool releases them or the start takes them in place of buffers it
would allocate, and so do its takes; a pooled buffer they release that the
start would have taken frees it nothing, as the start then allocates it.
`/status` counts the takes on a count that covered what the claim lacked, and
those that freed less though no unit waited for a transfer and no allocation was
refused meanwhile, by the host, the engine's limit or the driver
(`memory_governor.count_checks`): a refused refill cuts a release short by the
runways it would have moved, which is no overcount.

The log has a line for each decision of a request's claim
(`Memory: <class> claim of request N needs ...`) that waits, is short, is
met past the host or takes what costs work later, a unit from step 5 of the
[take order](#memory-rules) on (the next lane's buffers among them), with
what it took, once for each kind of need until an allocation of the claim is
granted; a claim of no request logs each take. A request's claim met by the
room or by steps 1 to 4 alone logs nothing: a decode taking each next page
from the cache logged such a met 1-2 times a second through a long reply.
Nor does a wait, until it has lasted a second: the same pages, each waiting a
tick for its copy to land, logged a pending and a granted a page.
The grant that ends a logged wait logs `granted`, since a wait can end in an
attempt that runs no `free()`, as the pages it waited for land; and a need
`free()` met whose attempt is still refused logs `met, yet refused again`, the
ledger having counted room the attempt did not find; the request then waits
for its next try rather than fail. `/status` shows the
cache's pages (`kv.pages_cache`), its evicted states (`state.evictions`) and
the pools' shrinks (`memory_governor.accounts`).

A claim for memory nothing needs yet, such as the Index runway's refill with
no Spill lane in service, takes only what costs nothing. The runway refills
at every point between commands where memory is judged, before admission and
at each command's start (`Engine::spillLanded`) and in the control pass
(`Engine::collectLandings`); under `--kv-spill always` pages whose copies
landed leave memory there first, so the next attempt finds what they gave
back.

A request in service keeps growing through host pressure and macOS's warning,
short of critical pressure, within `--max-memory`, first into cached pages no
request holds: it takes cached KV, and a cached state only where it sits on
the KV that goes next, since a state's buffers give it no page. A new request
waits while another is in service unless what the `Start` row may take meets
it, and with none in service it starts.

A prompt near the context limit can hold back every other start of its priority
or below until it ends, its prefill alone taking many minutes: in service, its
KV grows into the host's spare memory, which pauses other growth; a start beside
it takes only what the engine already holds, such as a lane's state buffers that
a finished request left in the pool or an idle cache the model rebuilds on use;
and the first start refused holds back the starts it leads that are not of a
higher priority of their own, its wait's limit restarting while the long
request works (below).
`/status` shows it: `admission.held_behind_refusal` counts the wanted starts
held back untried (above), `memory_governor.growth_allowed` and
`host_headroom_bytes` show whether
and how far the host lets the engine grow, `state.idle_gdn_cells`,
`idle_draft_rings` and `idle_context_windows` count the pooled lane buffers a
start can take, and `idle_cached_cells` the pooled cells a captured state
takes. A request's `timeout`, or `--request-timeout`, bounds the wait.

After a suspension, suspended requests resume before new work of their priority
or below, one at a time, higher priority first and then in the order they
arrived; the suspended requests a refused one holds back keep their resource
waits from running out. An unstarted request of a higher priority than every
suspended one starts first, by the same rule as outside recovery; while one is
refused, or waits for scheduling, no suspended request resumes. When all lanes are taken, the lowest-ranked resident can yield to
a new request of higher priority (`cache.priority_suspensions` in
`/status`). A promotion can let that resident keep its turn, as described
below. If memory is refused and no pending disk write can help, the
lowest-ranked resident can still be suspended at its original priority.
It resumes once a lane and memory are free. A request that takes a lane starts in it
at once: the next command is its prompt's, before any more work of the lanes
that remain, and a command between its passes that the suspension gave up runs
again only after it (on a 32-core M5 Max a Foreground prompt under four
Background decodes starts 63 ms sooner at the 27B's command times, 25 ms at
the 35B's). A new request below the priority of a running lane neither
starts nor takes a lane until no lane of that priority runs or it is promoted
to it (below), since it could not run before.

At each tick, a request outside the command in flight gains the elapsed
time since the previous tick if a higher-priority lane is prefilling,
decoding or waiting for its token mask. Waiting among peers preserves the
accumulated wait. Each 10 s of accumulated wait raises the scheduling
priority by one level, up to Foreground (`Scheduler::promoteStarved`), until
a command commits the request's prompt rows or a decode step for it. The
threshold does not bound first-token time. Strict priority starved Normal and
Background requests behind steady Foreground traffic for minutes with lanes
free; beside steady Foreground work that leaves it a lane and memory, a
Normal request now commits prompt rows or a token at least every 10 s plus
two commands, the one under way and its own, and a Background one every 20 s
plus two (engine-sim with prompts of 1,024 tokens, which counts new prompt
positions and tokens: a dispatched pass can be discarded or repeat old rows).
A promotion does not put a request at the head of its new tier: it starts the
request's wait behind later arrivals over (`Scheduler::promoteStarved`), and
the tier still orders its prompts by the overdue ones and then the fewest
remaining rows (`Scheduler::leadsBefore`). A long promoted prompt can
therefore wait longer than that bound behind Foreground prompts with fewer
rows left, until their turns took the units of G and the decode those owe
from it that make a short one overdue, whatever its own length
(`Scheduler::overdueAfter`).

When a higher-priority prefill directly replaces a command between passes,
whether the prefill's memory claims took the command or it was abandoned as
the prefill ran,
`Scheduler::abandoned` adds the measured time spent computing the discarded
rows to each interrupted request's wait. If all lanes are busy and a member
of that command gives up its lane to admit another request, the engine
abandons the command before scheduling the new prefill: the requests keep
their prior wait and continue to accrue time behind higher-priority work,
without the extra time for discarded rows.

A promotion normally ends when a command commits prompt rows or runs a
decode step. While a command is between passes, the lanes still sharing it
rise together, so that it goes on beside the higher priority's decode that
held it back, but the command keeps the priority it was planned at: a prompt
above that priority replaces it only if it holds a lane
(`Scheduler::yieldsTo`), where a command planned at a promoted priority holds
off prompts of that priority to its last pass.
Admission weighs the command's lanes at their promoted priority, past the
command's rows (`Scheduler::prefillAdmissionOrder`): a queued prompt can
wait behind such a lane with fewer rows left for the command's last pass,
which returns its lanes to their own priority.
Once the command has been abandoned each request accumulates its own wait
independently, and one promoted keeps the promotion for its next command.

When all lanes are occupied, the engine selects a resident by its original
rank. A new start waits if that resident's turn was scheduled at or above
the start's original priority: at its scheduled priority, or for a lane of
a command between its passes, the priority that command was planned at.
A command holding an ended lane can still yield to release it. A promotion
changes neither memory reclamation nor which producer a request waits for
to reuse a shared prefix.

While a request of a higher original priority waits to prefill, queued,
waiting for memory or a prefix, or in prefill, a promoted leader gets at
most one chunk, including any joiners, and a promoted joiner cannot bring
multiple chunks into another command (`Scheduler::bounded`): that request
would wait for the whole command. Otherwise a promoted command has the size
an unpromoted one would, a group where it runs in passes, and a group
interrupted between passes runs again at that size: its passes are as many
at fewer rows (`Scheduler::passesFor`), so a cut would cost their fixed part
for a fraction of the rows. A command already in flight keeps its shape. If
a prefill only rebuilds old rows and hands the lane back to decode, it keeps
its turn for one decode step. It has to compete again for another prefill.

Each promotion buys one command of the work above, the time it takes: a lane
more in its decode, a prefill unit cut to G or its floor's rows, or a
command in passes whole, a chunk of it while a request of a higher own
priority waits. Beside a Foreground lane that decodes without end and a
Foreground prompt every 8 s, a starved Normal and Background request cost
the Foreground lane 0.4% of its decode on Flint, 1.1% on the Studio's 35B at
18G, 6% on the Studio's Flash-Next, 10% on the M6's 27B with its Neural
Engine split off and 17% on the M6's Flash-Next, whose commands in passes
take seconds (engine-sim).
Under sustained load a request can still wait for a free lane, and a
foreground request can wait through several passes of a slower command.
Where memory does not hold the requests together, a promoted lane, or a
lane of its priority or lower that it ranks above, is the one that yields
as it runs short (`Engine::laneToYield`): over 1,000 of engine-sim's random
schedules at a 17G limit, 1,162 lanes yielded outside critical pressure,
1,070 of them beside a promoted lane, against 228 at twice the limit. The
replays after yields, those under critical pressure included, took 35K
prefill rows a schedule, against 0.3K.

### Expert store and regrowth

A run that can spill gets memory back from its KV instead, while each chunk the
store gives up costs expert reads from the SSD for the rest of the run: hence
its floor, all but what is lent to it ([above](#memory-rules)). Beside that
floor and cap the store holds the memory of the model's vision tower, in whole
chunks cut to fit it, the last a smaller one where it holds every expert
(`ExpertStoreOptions::loanBytes`), until a start brings an image to encode: the
store then gives back those chunks that have no room beside the tower with a
chunk's bytes left free (`ExpertStore::returnLoan`), and the others are elastic
ones from then on; the tower is read before the start's own admission
(`Runtime::Impl::loadVision`). The governor charges what the chunks
leave of the tower's bytes all along (`MemoryGovernor::setUnheld`), so no claim
takes them, no plan changes and the exchange passes at any memory pressure
(`MemoryGovernor::unheldAdmission`). The tower then stays until the weights are
released while idle. A tower that cannot be read, or whose file was written
since the start, ends that image's request alone with `vision_unreadable`: its
memory is freed, stays charged, and holds no experts until the next release, and the next
image reads the file again. The store starts at its floor, whatever the host
holds; before the engine is ready the ledger grows it into the room the host
leaves by the host's rule for growth (`MemoryGovernor::growToTargets`), its cap
the limit's, and the chunks above what it grew stay in the plan, so the context
does not move.

Regrowth waits for a quiet period because a chunk regrown sooner would go back
to the next claim, and each cycle costs its refill and compaction; on 35B such
retakes came 1-29 s apart. A try that falls short asks a temporary SSD cache
to copy ahead what it lacked ([disk tier](#disk-tier)), so that a later try
finds that cache free to go. A store a burst shrank so comes back a chunk per
30 s once requests stop going short, even when the burst's KV, cached, fills
the room. `memory_governor.growth_allowed` is false while the host refuses
growth into free room.

### Replay points and checkpoints

A request keeps its reusable model state at the last whole 32-token page before
its generation prompt, the text a chat template appends to open the reply: the
next turn may render it differently, so a follow-up resumes from there. When it
ends, it also keeps one at the last whole page of the tokens its reply holds KV
of (below), where a follow-up whose prompt renders the reply back token for
token resumes instead.

Until the request ends, suspended or not, that replay point is in use, and so is
the KV it restores through. When the last request using it ends, the point
becomes the newest ordinary state; the older points on its chain keep their age.
The cache gives up in one order, written once (`Cache::phaseAfter`), which the
walk and its count both read:

1. the checkpoints no running lane recovers from, oldest first: they save
   the least;
2. the dead leaves, KV no state restores through, which saves no prefill;
3. history whose leaving writes nothing (`Cache::freeHistory`), oldest
   first: superseded states ([sliding windows](#sliding-windows) says what
   supersedes) that leave keeping a copy on the SSD, or unwritten;
4. on a windowed layout, the tails' window units: superseded states, then
   the points behind the running lanes but each lane's newest, by recency,
   each only where its release frees a unit no lane holds;
5. the units of points on the SSD alone, which a reclaim writes;
6. by use, ordinary states and KV leaves in one recency order, in three
   passes: what leaves at no loss (an SSD copy stays, or a write makes one),
   the running lanes' recovery points, then what is lost. At the device
   limit, a running lane's claim in service that can wait and reaches what
   is in use, for its KV's pages or its replay point's buffers, can evict
   the oldest idle state to keep the lane's own checkpoint
   (`Cache::cheaperIdlePoint`), while it is uncontended: the lane's request
   is the engine's only one and no command is between its passes
   (`ClaimSpec::contended`), as for the replay point's own publication: a
   request that just queued may resume from that state, and the wanted
   chains name it only from the next control pass. An optional claim, a
   junction's or a checkpoint's buffers among them, makes no such trade.
   The idle state must have no state below it and no
   waiting request may need it. Its whole prefix must be shorter than the
   work saved by the checkpoint since the preceding state. Each choice
   compares the two oldest candidates again. Revisiting several old
   conversations can therefore cost more prefill.
7. what is in use, at no loss before lost, which only the claims
   [above](#memory-rules) may take.

Every release takes a state in one mode (`Cache::releaseMode`): demoted, its
RAM copy leaving through its SSD copy or the staging buffer's write and its
tail's units as their window parts are written, or evicted with its copy. One
predicate says whether a point's SSD copy stays as it leaves memory
(`Cache::copyStays`), and the release mode, the tails (4 above) and sparse
history all read it; it answers alike before and after the point's own
release, so a count and its take judge a point the same whichever releases it
first. A copy stays unless keeping it would wait for a write that does not
come: a copy whose parts landed stays in every mode, so a persistent tier's
landed point is demoted, never lost; where the KV tier takes no writes (no SSD
cache, a file that stopped taking writes, the write budget spent), a point
whose window parts are unwritten is evicted.

Sparse history decides which history is written (`Cache::historyWritten`): a
superseded point no request uses, leaving memory without a complete copy, is
written where no point of its chain within the spacing below it has a copy
that stays. So a chain's first point is written and then one point per 8,192
tokens (`Cache::kSparseHistoryTokens`, the default of `Cache::sparseHistory`;
`--cache-history-spacing` sets it, from 4,096, `Cache::kSparseHistoryFloorTokens`,
below which a claim at the memory wall on a temporary tier finds nearly every
history point waiting for its write and frees a fraction of its pages),
and a go-back recomputes at most about the spacing while the SSD cache takes
writes (`Cache::takesCacheWrites`) and has room for history: a history write
takes room only from what the quota holds at rank 0 and from rank-1 copies
used before it, or is refused (below), so a full cache keeps what was used
more recently and older history is recomputed in full. In one rare shape the
bound does not hold: under memory pressure a lane's checkpoint in RAM that a
reclaim would write counts as the point the history above it spaces from, so
that history leaves unwritten, and once the lane retires the checkpoint without
a copy a go-back recomputes from the next copy below, which can lie more than
the spacing back. It only costs recompute. The rest of history leaves unwritten, early (3 above). On a windowed
layout a kept point's tail's window parts are written as transfers are polled
(`Cache::writeWindowsAhead`), not left to a walk that writes (5 above): its
release queues them, and on the SSD alone it holds its units only while they
are queued or in flight. Where they cannot be written (the tier takes no
writes, or refuses the write at history's worth) it is no copy that stays, and
the tails take it for its units. Until its parts land, a claim that cannot
write them, a page scan or one that cannot wait, may take an idle
conversation's newest point before them: the window is the write's latency,
and a claim that waits never does. A point's write has one worth
(`Cache::writeWorth`): history no request uses ranks with history in the SSD
quota, any other point as a point, each by its last use (below).

Every state the cache gives up leaves through one exit
(`Cache::releaseState`): the walk's releases, those a lost leaf, a poisoned
block or an unwritable unit takes with it, and the quota's give-ups for a
write's room; that each frees what its count named is a test assertion
(`Cache::checkAnswers`). What no count foresees counts as freed elsewhere
(`Cache::unitsFreedElsewhere`): the quota's give-ups, the points a poisoned
block or an unwritable unit takes, and in a take whose write made room by
giving up a state, or a copy under one, the releases with no write after it,
as the point that give-up left history may then go. A count judges how each
state leaves against the states it evicted before, as its take meets them,
and a take settles what lands once over all its steps (`Cache::take`): a
release nets only the landing the take as a whole cancelled of what the claim
was credited.

A prefill command captures the state of each boundary it reaches, in buffers
reserved before it runs. A junction or a checkpoint retires its lane's
checkpoint once published, and a checkpoint the same command would capture before it is not captured at all; the prompt's
replay point and the head's state (below) keep the lane's checkpoint cached,
and a command captures one before them. Until a state retires it, that
checkpoint is the lane's recovery point, which a command that is cancelled,
expires or fails leaves to a retry, so no state takes its buffers, or room a
reclaim could make of it, before its command. Refused the pool and an admission
while its lane holds a checkpoint no reader pins, a state ends its command at
its boundary and is taken from the lane once the command has completed: a
junction or a checkpoint in that checkpoint's buffers, which it takes first,
the replay point and the head's state in them only when refused again; an
uncontended replay point at the engine's limit first lets the ledger take an
idle state cheaper to rebuild (`Cache::cheaperIdlePoint`), and takes the
checkpoint's buffers once that falls short, refused again or with nothing
freed at once. A
checkpoint only on disk, or whose buffers a write still reads, gives none, and
stays until the state is published. A checkpoint whose predecessor a reader pins ends its command too,
and is published only once the pin has gone. Refused, the replay point, a claim of its request in service that
can wait and reaches what is in use, takes what its row allows in the fixed
order (a cache the model rebuilds or a chunk of the store among them), waits
for memory on its way back, the copy of uncopied cache it starts included,
and only then takes the oldest state in use. Refused then by the host alone, it takes its
buffers as memory the request in service needs, as that request's KV does:
a headroom between the 1 GiB margin and the margin plus one state would
otherwise refuse every replay point once no cached state is left to recycle.
A junction's or a checkpoint's buffers are an optional allocation: neither
waits for a write, and the host's margin refuses both. A state whose lane
holds no such checkpoint makes that room before its command, and still refused ends its command at its boundary. With the SSD
cache, a state its command could not capture and memory still refuses is
written from the lane unless another write is in flight. A disk copy in use may
displace the oldest copy in use, and ordinary or optional work never displaces anything in use. Nothing
in use is pinned, so running work that needs the memory still takes it once
nothing else is left. A resumed lane that lost its prompt's replay point
rebuilds it on the way; the point its generated history reaches is a disposable
checkpoint.
`/status` reports under `state` the replay points unfinished requests hold
(`in_use`, zero when idle) and those evicted all the same (`in_use_evictions`).

Requests sharing a cold prefix can wait for a resident request's planned recovery
point, including one whose prefix is still being restored from disk, then enter
through the ordinary cache restore path. Waiting requests hold no lane or KV
pages and return to ordinary admission when no useful producer remains. A
producer's command ends at the boundary a waiting request resumes from. Late
arrivals can extend the plan where a whole draft window can still be captured
for the new boundary.
Higher-priority work does not wait for a lower-priority producer. `/status` exposes
`scheduler.waiting_prefix` separately from resource waits.

Long prefill uses disposable rolling checkpoints every 4096 tokens; none is
planned within one prefill chunk (2048 tokens) of where the request resumes or
of its replay boundary. Each retires only once the next one or a junction is
published, which takes its buffers, when memory refuses others, only after its
command has completed: a request whose command is cancelled, expires or fails
keeps it, and a retry resumes there. One only on the SSD retires when that
state lands.
The last stays cached once the replay point is published: a later request that
shares the prompt up to it, such as another conversation with the same long
system prompt, resumes there instead of from the start. So does the last one
below a prompt's head once the head's state is published (below). It stays only
if that state fits beside it; refused memory, the state takes its buffers
rather than another lane's checkpoint. With the SSD cache it costs a write as
well: reclaim takes checkpoints first and writes the states it evicts to the
SSD, this one too (47 MiB for 27B), and one published straight to the SSD,
when no RAM slot took it, stays there. These writes draw on the SSD cache's
write budget when one is set, which drops them while it is spent, a suspended
request's own too, and a full quota makes room for one as for any state's
write ([disk tier](#disk-tier)): one a reclaim evicts takes only the points
used before its own, one published straight to the SSD, the newest, any
point.

A prompt's head, its system prompt and tools up to where the template opens
another message (`head_tokens` in the request frame), gets an ordinary state at
its end on first prefill whenever it lies past where the request resumes,
however short: unlike a junction's, its gain is the whole head on every later
conversation that shares it, so a head under a draft window (a small harness's
system prompt and tools) keeps a state too. It is kept and evicted as
any ordinary state, so the next conversation sharing the head resumes there,
from RAM or from the SSD, instead of prefilling the head again. A persistent
SSD cache copies it ahead as it copies a replay point, though its conversation
went on from it (`WriteBehind::published`'s head, `Cache::persist`), so that a
restart or a crash leaves it on the SSD; only a reclaim had written it there,
and after a restart the next conversation prefilled the head again where none
had, 17.3 s for a 9.7K-token head on Qwen3.8-27B. It costs one state's write a
distinct head, 4.4 MiB for Inkling-2-Mini, 19.6 MiB for Qwen3.6-35B-A3B and
46.9 MiB for Qwen3.8-27B, beside the head's KV, which the replay point's copy
writes too.
Only a conversation whose prompt matches the head up to that page shares it,
and an agent's head ends in text of its own: its system prompt's environment
block (the working directory, the git status) comes after the tools. So the
head's state keeps the lane's last prefill checkpoint below it cached, as the
replay point keeps the one below it: a conversation whose head first differs
inside the head's last page, or a new session in another directory, resumes at
that checkpoint instead of from the start. It lies at most the checkpoints'
spacing, 4096 tokens, below the head's state, or less than 6144 where the
prompt's replay point lies within a prefill chunk past the multiple of 4096
below the head, which then holds no checkpoint; a head whose state lies at 4096
tokens or below keeps none, as a cold prefill plans its first checkpoint at
4096. It costs one more cached state a head, 4.4 MiB for Inkling-2-Mini, 19.6
MiB for Qwen3.6-35B-A3B and 46.9 MiB for Qwen3.8-27B, and no base KV: its blocks are
the head's. On a target with sliding-window layers it also holds its tail's
window units that no other state holds ([sliding windows](#sliding-windows)):
up to 82.5 MiB on Inkling-2-Mini (32 blocks of 2.58 MiB) and 21.7 MiB on Flint
(16 of 1.35 MiB). It stays a checkpoint, which reclaim takes first (and, with the SSD
cache, writes to the SSD), as the replay point's is: no lane uses it once the
head's state is published, and it serves only a conversation whose head ends
differently, where the ordinary states that reclaim takes after it, the head's
among them, serve every conversation that shares their whole prefix.

A cached state holds a cached cell of the target's GDN state and the draft's
context window, not the draft's rings. The cached cell
(`GdnStateLayout::cachedCellBytes`) keeps every layer's convolution rows and
the auxiliary state as a lane's cell does, and each layer's recurrent state as
int8 codes, each block of 32 values of a value row with a bf16 scale, the
block's largest magnitude over 127 (`ops::StateCodec`): 38 MiB of the 27B's 47
MiB state, where the FP32 state takes 144 MiB. The codes are made once as a
state is captured and decoded once as it is restored, so the running state
keeps its format; the relative error of a decoded state is 0.8 to 0.9% on the
27B, 35B and Qwen3.8-Flash-Next alike. A block that holds NaN or an infinity
gets a NaN scale and restores as NaN, every value of it, so a state that was
not finite never comes back as one that is. A row's scale fits GDN, whose decay is per
head: a scale per key column, across rows of very different size, had 2.4
times the error and 6 to 10 times the effect on the next-token distributions.
Lanes and cached states pool their cells apart (`QwenBufferPool`): a cached
state's eviction returns a cached cell and a window, never a lane's cell, so
`statesToActivate` counts states only for windows, and `idleBufferBytes` a
cached cell's bytes for each.

The window is the context row of each of the 2048 positions the rings cover,
from which every draft layer computes its keys and values, in 4-bit codes over
groups of 64 values with each group's fp16 scale and minimum
(`DraftStateLayout::windowBytes`: 5.6 MiB for 27B and 2.25 MiB for 35B, where
the rings take 40 and 48 MiB). Prefill keeps a lane's window beside its rings;
a restore that continues the rings computes them from the window again at the
start of the request's first prefill chunk (`DFlashDraft::addContextRebuild`).
A prefill chunk captures each state at a row of its rows
(`ModelBatchItem::stateCaptures`) into buffers reserved before it runs: every
GDN layer's dispatches stop at a state inside the rows, store its convolution
rows in the state's cell and go on from them, while the recurrent state goes
on in the lane's cell in place (a scan in blocks starts its blocks again there,
so the rows after a state differ by fp32 roundings from those of a chunk that
captures none), and a dispatch of the codec stores the codes
of the state the layer reached there; the state's window is a copy of the
lane's as the chunk finds it plus the chunk's rows before the boundary, since
the chunk's later rows take the slots of the state's oldest rows in the lane's
window. A state at the end of a lane's rows in the chunk takes its codes the
same way; the rest of a state at the command's end is copied from the lane
after it (`QwenStateStorage::copyBeside`). `snapshot` and a state written
straight from a lane to the SSD run one command of the codec, and a restore
one of its decode, between commands: a restore from RAM decodes the cached
cell into the lane's, and one from the SSD reads the slot into the lane's other
cell, which the lane's next transition writes before it reads it, and decodes
it from there, its promoted RAM copy taking the codes as they came.

Decode keeps each lane's window current with its rings too, and a cycle whose
retained rows may reach the next whole page reserves that page's state
(`Engine::reserveReplyCapture`). Its claim takes what frees at once, as any
optional claim, but no running lane's recovery point, which each lane's next
capture replaces only once published: those are pinned while the claim runs.
After a refusal, later cycles at that page try the lane's pool and the room
alone, so a reply walks the take order once a page.
There is one case where the first attempt also uses only available space.
If the next page is just one page beyond a resident prompt state and the
first checkpoint up for eviction covers an earlier part of this same
prompt, keep that checkpoint. The new state would save at most one page
on a continuation, while an edit near the end could otherwise force a
full prefill. Later pages can still claim memory as usual.
No claim of a Spill lane's request, its capture's included, takes the free
Index pages its own next page moves into (`EngineVictims::movesInto`).

A decode step leaves the rows it retains on the tape of the cell it writes for
the lane's next step to fold into the GDN state, so the cycle folds the rows
before the page alone and stores the result's codes in the state's cell
(`ops::GDN::addFold`: the next step's arithmetic, then the codec's, so the codes
are bit for bit those the codec makes of the state the next step holds; it reads
the 27B's 144 MiB state and writes 38 MiB, where a fold into a lane's cell and
the codec after it would move 470 MiB), and the state's window is a copy of the
lane's plus those rows' context; the completion seals the state only where the
lane retained those rows. Both writes are one function of the runtime
(`encodeDecodeCaptures`), which names the rows a lane retained: the path of its
rows its acceptance wrote, whose first rows before the page both take.

A target captures in decode where its fold gives the whole state at the page
(`QwenTarget::foldsState`): Inkling-2-Mini's state is its convolutions' input
rows alone, which its commit writes after the retained rows from the inputs its
verify left on its own tape, and its fold is that dispatch over the path's first
rows into the state's auxiliary state (`ops::ShortConvolution::addFold`), bit
for bit what the commit writes where the lane retained exactly those rows. The
Qwen4 architecture's auxiliary state, Qwen3.8-Flash-Next's and Qwen4-35B-A3B's
alike, is its PLE history and its indexer's pending keys, which its commit
writes after the retained rows from the convolution inputs and raw keys its
verify left in the step's scratch; its fold is the commit's own dispatches over
the path's first rows (`ops::NgramEmbedding::addFold`,
`ops::BlockIndexer::addFold`), bit for bit what the commit writes where the lane
retained exactly those rows, and leaves the indexer's blocks to the lane's
commit; a page ends an indexer block, so a state's pending keys are zeros.

Each published state is a rolling checkpoint of the reply that retires the one
before it or spares it, which a preempted lane resumes from once its KV holds a
token past it, and the last, once the request ends, is the reply's state: the
point a next request whose prompt renders the reply back token for token resumes
from, that of a reply cancelled or ended by a stop sequence too, as far as the
prompt renders it back. The prompt's replay point stays the point its
conversation resumes from, the one reclaim keeps as the resume point and the SSD
cache copies ahead, which a retry, or a next prompt that parts from the reply
before any state it kept, resumes from.

Resumed from a reply's state, a next turn holds the reply's rows as its decode
computed them, not as a prefill of its prompt would: a GDN target's decode
advances the state by the rows it accepted where a prefill scans its rows in
blocks of 16, which leaves the state a little off a prefill's, in its codes and
in the running format alike. With the prefill scans before 1.9.0, against a cold
prefill of a 309-token next turn, its next token's distribution lay at KL 3.0e-3
on Qwen3.6-35B-A3B UD-Q4_K_M through its codes (6.4e-3 in the running format,
5.8e-5 from a bf16 state) and 1.0e-5 on Qwen3.8-27B UD-Q4_K_M (16-core M5 Pro),
where a state a prefill captured lies within the release logits check's noise
floor (1.2e-3) and Inkling-2-Mini's, whose decode leaves no recurrence in its
state, at 1e-6 to 7e-6. The Qwen4 architecture's decode drifts further from its
prefill, though its state is the lane's bit for bit: Qwen4-35B-A3B's lay at
1.36e-2 on its MLX 4-bit checkpoint through its codes (2.85e-2 in the running
format, 6.0e-3 from a bf16 state) and 8.2e-3 on UD-Q4_K_M (2.6e-3, 1.5e-3), and
Qwen3.8-Flash-Next GSQ-RCO Q2_0's at 1.6e-3 (1.1e-3, 5.8e-4), on the 16-core M5
Pro, and at 4.3e-3 after a 103-token reply on a 24 GB M6, its experts streamed.
model-runtime-oracle's reply_state_cold holds a GDN target's to twice the
largest of the other families', 1.3e-2, the Qwen4 architecture's to twice the
largest measured on it, 5.7e-2, and every other state to 1.2e-3.

A reply's state is opportunistic (`StateCache::markReply`): reclaim takes it
among the units that free for nothing, a checkpoint first in the cache's order,
and never writes it to the SSD, as only a next prompt that renders the reply
back resumes there, and a running reply's is replaced a page on. A capture at a
page that holds a checkpoint already, a peer's prefill checkpoint or the state
an identical earlier turn kept, reuses it as it is. A chat client that sends no
reasoning back never renders a reasoning reply back: kept as ordinary states,
the replies of 11 such chats served in turn at a 22 GB limit left their
follow-ups 1 cached prefix of 22. Each block a reply's decode published wholly
past its prompt keeps a mark (`Cache::noteReply`) while the KV cache holds it,
whether a state was captured there or not (a block shared with the prompt shows
nothing: a client that drops reasoning renders a think opener the same, so a
reply under 32 to 63 tokens cannot show it), and a request whose start's match
reaches a marked block renders an earlier reply back
(`CacheLookup::rendersReply`), as agent clients that send their reasoning back
do. For such a client `Engine::finish` normally makes the last reply state
ordinary, stamped after the prompt's replay point, if it lies at least a page
past the prompt. A state at the end of the block shared with the prompt saves
under 32 tokens of prefill and stays opportunistic. Reclaim and write-behind
treat the promoted state like the replay point, so a later turn may restore it
from the SSD. A turn that leaves out the earlier reply leaves its own state
opportunistic again. Each conversation is judged by its own chain, so clients of
both kinds share a server.

A chat template can write a call otherwise than the model did, and the client
can change it: the next prompt then parts from the reply there, pages before its
end, and would read a long reasoning again. So the reply's last state before its
first call stays beside its later ones as a spare. The request names the token
of a call's tag and the tokens that then only a call holds
(`EngineRequest::callOpening`, from `ChatFormat.call_mark`): where the tag may
open another message too, as Muse's and Inkling 2's, `Engine::followCall` holds
the state before the newest such message until the next one opens or the reply
ends, unless these tokens follow. The state becomes the spare when the next one
is published, instead of retiring (`Engine::publishStateBoundary`), which takes
no capture: one state more a reply that calls, 19.6 MiB on Qwen3.6-35B-A3B and
46.9 MiB on Qwen3.8-27B, and on a windowed layout the units of its tail. A
refused claim drops the spares one by one before anything else is freed
(`Engine::allocate`), and a reclaim for the host takes them before any other
state, unwritten, so a spare costs no conversation a state. It goes once a later
prompt went on past it (`Cache::retireSpares`). The server gives the prompt the
model's own tokens up to the call (`GeneratedTurns`, which cuts a reply after
each of these tags).

When the host refuses a capture short of critical pressure, a lone Resident
lane with no pass command may borrow two slots in the prefill arena
(`Runtime::borrowReply`). One holds the last complete page's state while
the other takes the next. A probe cannot see either. Prefill or suspension
discards them. If the request ends uncancelled and still alone,
`Engine::saveStagedReply` can try once to publish a state at least a page
past the prompt. It returns the lane first and copies into idle buffers,
exchanging at most one running cell for a cached cell no larger. Without
a persistent cache or a writable KV tier this copy stays opportunistic
even for a client that renders replies back, leaving the prompt ordinary.

With or without an SSD cache, a Resident request ending alone without
cancellation can leave two ways back into the conversation. While idle
the engine may favor the reply for a continuation if the prompt is the
resume point, or the prompt for an edit if the reply is the resume point
(`Cache::idleAlternative`). Either capture path qualifies. This reserves
no memory and schedules no write. Each pass checks that the extra state
and its unshared KV pages, the pages rounded up to whole extents, fit
both the 1 GiB margin and current headroom. The preference ends at the next
request, on weight release or critical pressure, or when the state is
lost, replaced or copied to disk.

A suspended lane whose reply holds at least `WriteBehind::kMinimumTokens` past
its prompt's replay point keeps its reply's newest state
(`StateCache::markReply`), whatever its client: the point it resumes from, which
a reclaim meanwhile writes, once, and which its next capture after the resume
retires. A shorter reply's checkpoints stay opportunistic: once they went, the
lane replays its reply from its prompt's replay point, as one that captured
none. A lane suspended right after the cycle that captured the page its KV ends
at resumes below that state whichever it keeps, as a resume replays a token at
least. A decoding lane's latest state retires only once the next is published,
beside which its cycle holds that next state's reservation, so once the lanes
end the pool holds those reservations' cached cells beside the lanes' cells
(`state.idle_cached_cells` 2 beside `idle_gdn_cells` 8 after four lanes'
300-token replies at a 22 GB limit), which a claim takes first (step 1 above). A
target without GDN layers or auxiliary state keeps no state in its cells: they
have no bytes, every lane and state shares one empty cell that holds no memory,
so a lane holds the draft's rings and window and a cached state the window
alone, and `state.idle_gdn_cells` and `idle_cached_cells` stay 0.

### Prefill and decode scheduling

#### Decode commands

A decode cycle is one command in two parts
(`MetalBackend::submitCommandPartsAsync`): the draft's part goes to the GPU as
soon as it is encoded, and the target's forward and the verify's commit are
built, validated and encoded behind it while the GPU runs the draft, which
takes longer than that host work (2.35 ms of GPU against 0.29 ms on
Qwen3.6-35B-A3B at one lane, M5 Max; built whole, the cycle took 0.28 ms
longer, 1.7%). It is one command to the backend's gate and watchdog, and its
ticket's GPU time runs from the draft's start to the commit's end, a
constrained cycle's wait for its masks included. The runtime writes every input
the draft reads before the draft's part goes: the second part's builder runs
while the GPU may read, so it writes no buffer the draft's part reads
(`Runtime::decodeAsync`). A second part that cannot be built leaves the command
its first part, and the backend as healthy as a refused command leaves it.

A decode cycle also leaves the next cycle's draft layers behind it, a tail
(`MetalBackend::submitCommandPartsAsync`): a buffer committed after the
cycle's last, outside its command, which the GPU runs while the host takes
the cycle's results and plans the next cycle. Its inputs come from what the
verify left, on the GPU (`ops::DraftAttention::addAhead`): each lane's
anchor, the last token it retained, and its next position, the cycle's plus
the rows it retained, which give the draft's block, its RoPE rows and its
attention's cache lengths. The next cycle continues the tail, its first part
the draft's head and proposals, only where the same requests in the same state
lanes decode at the positions and anchors the tail derived and no command came
between (`Runtime::Impl::continuesDraftAhead`); its GPU time then adds the
tail's run, not the GPU's idle time between the two. Any other
command, and a release of memory, waits for the tail first, and a decode
cycle that does not continue it writes its own draft inputs only then. The
tail computes what the cycle's own draft step would, so outputs are those of
a cycle built whole. Without it the GPU stood between a verify's end and the
next draft's start for the completion's notice, the results' reading, the
next plan and the draft's encoding, and the commit's start: 0.25-0.27 ms a
cycle on a 16-core M5 Pro and 0.31-0.34 ms on a 32-core M5 Max
(Qwen4-35B-A3B, one lane, 4K, decode-profile).

Greedy, sampled and constrained requests share decode batches; each lane keeps
its own sampling policy and seed, and a greedy lane takes the argmax path in any
batch. A batch with a constrained lane runs its cycle as one command too
(`ConstrainedDecodeTicket`): the server computes each constrained lane's masks
from the draft's end on, while the GPU runs the target's forward, and the
selection, in which only the constrained lanes read masks, is encoded with the
rest and held back until they came (`EventStep::Kind::Hold`,
`CommandTicket::proceed`). A lane's mask request carries its rows as their tree,
each row's token and its parent row, and the server's grammar walks it depth
first and only forward, on a copy of the request's committed matcher, each row
with several children giving each but its last a copy of its own matcher, so
each row's mask follows its own path. No matcher takes a token back: LLGuidance
before 1.10.0 keeps its last mask keyed by its lexer state and parser row index, which
another branch can reach again after a rollback with other parser rows under it
(#790). A row whose token the grammar rejects there, and every row below it,
takes its parent's mask, as the target never accepts it. With the masks come
the tokens the grammar forces after each row's path, as pairs of a row and a
token, which the next cycle proposes as its host chain where the path the
lane retained ends at that row and its anchor begins them
([Drafts](models.md#drafts)). A mask request the server leaves
unanswered for 5 s fails that request with the retryable `mask_timeout` (HTTP
503), and an ended request's lane needs no mask, so a stalled grammar holds the
batch's command far shorter than the watchdog lets one take
(`supervision::kCommandTimeout`).

#### Which prompt leads

Prefill takes the ready lanes of the most urgent priority. Within it the lane
of the fewest remaining rows leads, then in submission order, but for an
overdue request, which leads, the oldest first.

#### When a request is overdue

A request is overdue once later arrivals' turns took from it, for each other
lane of a full batch, seven at most (`Scheduler::kOvertakeLanes`), what the rest
of its own prompt takes to prefill, by the cost line below, or where longer a
unit of G and the decode it owes (`Scheduler::overdueAfter`). So a prompt worth
a unit or less waits out 2.25 s of them at the default's four lanes, three times
G's 500 ms and the decode share's half of that, and 5.25 s from eight lanes on,
where 64 lanes' 63 would hold it back 47 s; an agent's turn of 1,000 rows on
Qwen3.8-27B on the 48 GB M5 Pro, 1.5 s of prefill, 10 s from eight lanes on; and
a 16K prompt there two minutes, the most any prompt waits out
(`Scheduler::kMostOvertakenMilliseconds`), where one of 128K would wait half an
hour.

A promoted prompt waits out the units of G alone, as each promotion buys one
command and starts its wait over: by its own length a Normal 16K prompt beside
eight Foreground clients' prompts of 200 to 400 rows would answer after 872 s on
that Mac's costs, two minutes for each of its commands, where it does after 176.
At one lane nothing is waited out: every request is overdue and prompts start in
arrival order, never the shortest first.

A turn is a prefill command of its priority and the decode cycles of that
priority since the turn before, those that ended while the request waited, with
a lane or for one. A turn that serves later arrivals and not it adds its time,
and one that serves it, a joiner too, takes back its rows' share of its own, so
a join of a few rows leaves most of the wait standing. The decode counts because
the request waits it out, and beside many lanes it is most of the time: counted
in commands alone, 3.5 s lasted 18 to 21 s beside some 53 decoding lanes of
Qwen4-35B-A3B on a 48 GB M5 Pro, whose memory held no more of its 64 for 64
clients' prompts of 86 to 334 tokens, and the longest of those waited up to 23 s
while shorter ones took each lane that ended. Such prompts wait for a lane, not
for prefill, so their order shares the wait out and does not change its mean: in
engine-sim's replay of that load the first tokens' p95 falls from 24 to 15 s and
their p50 rises from 0.5 to 3 s, at a mean of 6.2 s. Under a backlog the decode
between units is about what they owe, which the threshold holds too, so the
order follows the units as it would counted in commands.

The threshold decides when a request passed over by later arrivals with fewer
rows left leads, as an agent's turn passed over by chats does: that request's
first token against the shortest-first order, which answers the later arrivals
sooner. It follows the prompt's own length: units on that Mac's 27B took 1.7 s
at the median and 2.6 at most at 16 clients when it was set, so seven of G alone
made an agent's turn overdue after some two commands, and a long prompt as soon,
though its first token waits for its last command and a command run early brings
it no sooner.

The wait has no option of its own: `--decode-gap` sets its least through G, as
it sets the units G bounds, and `--decode-share` through the decode they owe,
and the long-prompt share below, not it, bounds what overdue long prompts take.
A lane a command is planned without is blocked, not passed over. Time is
counted, not commands: as many commands of cache hits a few hundred rows each
would make a long uncached prompt overdue as long commands do.

#### The share of overdue long prompts

A long prompt, one a command of its own leaves short of its end, is overdue only
while the units overdue long prompts lead ahead of lanes that would lead them
otherwise stay within the long-prompt share of prefill time, 35%
(`SchedulerConfig::longPromptShare`): every prefill command adds that share of
the time it took to a credit, whether or not that time prices later commands, as
a command whose completion ran the Neural Engine's FFN again does not, and one
such unit takes all of it back; the decode in a turn adds nothing and takes
nothing, as the share is prefill's. Such a lane is a ready one or a start
admission left waiting for scheduling with a lane free for it or a lower
priority's to take, as admission starts a prompt only for a command that serves
it (below); one that waits for a lane to end loses nothing to the long prompt,
so at one lane, where a prompt holds the only lane, a long prompt takes nothing.
A long prompt is overdue while the credit is not below none, which it never
rises above, so time no long prompt took is not kept for later. However many
long prompts wait, they share it, the oldest overdue first; shorter overdue
requests are not held to it. `scheduler.prefill_unit_causes` reports the time
the credit lost as `long_prompt_ms`.

#### Chunks, groups and passes

The leader takes a chunk, or two that [take turns](#mixers-of-moe-targets)
beside the Neural Engine while no lane of its priority or a higher one decodes,
or a group of the model's command rows (four chunks), evenly split, where its
command runs in passes over the model's layers: on a target whose weights stream
(`CommandLimits::streamsWeights`), or for a lane whose history has Index pages
or may gain them, which a group reads once.

A group runs in passes contended or not, each of no more layers than fit in G,
the decode gap target, 500 ms unless `--decode-gap` sets it
(`SchedulerConfig::decodeGapMilliseconds`), at the time a layer of the last
command's heaviest pass took, scaled up where the group has more rows or its
heaviest layer more attention pairs, never down: a command's fixed part, its
experts' reads, does not shrink with its rows. Its first passes leave room in G
for the SSD's time to read what the memory lacks of its prompts' table rows
(`Scheduler::readTimes`), for which one of them waits. Before any command is
measured a group runs a pass a layer. Once a pass of any command in passes ran
its heaviest attention layer, the layers left are split again the same way at the
time a layer of its heaviest pass from there on took (`Scheduler::nextPass`), so
a group whose first passes were sized for more work than it has runs in about its
time over G passes. The time of a pass before that one holds none of its
attention, and that of the first pass, where rows are left to read, a wait no
other has: the planned passes then stay.

A group of a mixture runs the experts of each two chunks as one run, which reads
a layer's experts, and pads each one's last tile, once for both
(`QwenTarget::addPrefillLayers`). The plan takes the scratch for it on GPUs with
matmul quads (`ModelMemoryPlan::joinExperts`): on Qwen4-35B-A3B, whose own
scratch shares the arena's memory, 0.06 GB if the plan holds eight times that for
states and K/V, on others if it holds 32 times that. A context asked for and the
requests at once that the plan runs without it come first
(`EngineMemoryPlan::runsAsMany`): Qwen3.8-Flash-Next's 0.17 GB would cost
requests of 16K and 32K tokens a place each on a Mac that streams its experts,
which so runs each chunk's alone.

A pass holds whole layers, so passes are sized by the time a layer
took, not by the groups' own cost line, fitted as the ones below, which prices
a whole command, its layers together, and so only how long a waiting group's
prompt takes.

#### Units beside decoding lanes

Any command but a group's runs whole in one pass: a chunk, or, while a lane of
its priority or a higher one decodes, the most whole tiles of the leader's rows
that the commands' cost line puts within G at the leader's depth
(`Scheduler::cutRows`). The line prices a command at a fixed part, a part a row
and a part a query-key pair over its attention layers, fitted as the decode cost
line is (`model::CostLine`): least squares over the latest timed commands that
ran whole, each weighing 0.97 times the next, the fixed part and the pair's part
shrunk toward none as five commands would pull them, so that commands whose rows
barely vary, as a split's units at its least rows, are priced through their mean
at about no fixed part, a command counted at most twice the larger of its price
and the mean. Commands below the least rows of the Neural Engine split, whose
FFN runs on the GPU alone, and those from them have lines of their own, each
priced by the other's until it has a command; before any command was timed a row
costs G over the floor's rows.

But for a prompt's last two, no unit beside a decoder holds fewer than a floor
of 512 rows (`Scheduler::kFloorRows`), so one passes G only where those take
more at the leader's depth or it takes in a rest of at most a tenth of a unit
(below). The floor is there as a unit pays its command's fixed part whatever its
rows. In engine-sim the M6's dense 27B with its split
off, 132 ms a command and 2.97 ms a row, holds some 120 rows in G. Cut to those,
a 64K prompt beside two decoders prefilled 35% slower than alone, and beside a
Foreground decoder with a Foreground prompt every 8 s a 1K prompt waited 8.5 s
for its first token; the prompts filled the four lanes and preempted a starved
Background request each time, which progressed once in 96 s. At the floor the
64K prompt prefills 4.8% slower than alone, the 1K prompt waits 5.8 s, 6.8 s
beside the starved requests, and the Background one progresses every 24 s. What
the floor costs is a unit past G on a slow model or a deep history: on that
dense 27B 1.66 s at a prompt's start and 2.6 s at 64K, where a decoder's longest
gap beside the prompt is 2.75 s, and on the 48 GB M5 Pro's 27B with its split
off 0.86 s at a prompt's start. The last two units are even shares of whole
tiles, and a rest of at most a tenth of a unit (`Scheduler::kWholeRest`) gets
none of its own where a chunk has room for it, as a short unit would pay a fixed
part for few rows. Even shares of a whole prompt reach a state on its way later:
in engine-sim the requests that waited for one started 0.5 to 1.5% later.

A runtime whose Neural Engine split is on has its floor at the split's least
rows where those are more (`CommandLimits::minimumUnitRows`): no share holds
fewer, and a rest below them is shared by the units before it, so that, as with
its chunks, no command a prompt leads holds fewer of its rows than the split
takes but its last and one that ends at the state a waiting request starts from
or at a state boundary whose capture was refused. Its units so pass G: on that
48 GB Mac, whose split took chunks from 514-543 rows over its starts, they held
510 rows and took 0.83 s under the load scenario's 16 clients, with a p99 of the
gaps between a stream's events of 1.2-1.4 s. On an M6's Qwen3.8-27B UD-IQ3_XXS,
whose split takes chunks from 512 rows by default, units hold 512 rows. The
split's share of the FFN still follows a command's rows: from 1,024 rows a
command runs in two steps at a share of its own, on that 48 GB Mac 0.50-0.53 of
the channels against 0.35 in one step, so a prompt beside a decoder, where its
units hold fewer rows than that and its chunks alone do not, computes less of
its FFN in the split's W8A8 and its logits differ slightly. The scheduler
refreshes the model's limits between commands. When the [Neural Engine
split](#neural-engine-prefill) pauses or stops, it uses the GPU cost estimate
and a 512-row floor, as with `--disable-ane`. When the split resumes, its
calibrated minimum and cost estimate apply again.

A request that decodes beside a prompt of its priority or a lower one so
waits between two of its token events at most about G and one decode cycle,
a unit and the decode command after it, whose predicted time
G bounds too ([kernels](#kernels)), unless a unit passes G as
above or the gap has another of the causes `metrics.decode_gap_causes` counts.
A smaller G keeps those gaps shorter and prefills the prompt slower: its units
pay their commands' fixed part, or its passes their turnaround, more often. It
shortens units down to the floor's rows and passes down to one layer; where
those take longer than it already, as at 250 ms the 27B's on the 48 GB M5 Pro
with the split and a dense 27B's without, it changes only the decode cycle's
bound.
`scheduler.bound_cuts` counts the plans whose leader such a cut, or a
promotion's bound to one chunk, gave fewer rows than it would run alone,
and `scheduler.prefill_unit_causes` each unit by what sized it. A command's
time counts its stages of a streamed PLE table's rows, which decoding lanes
wait through as through its work on the GPU. One whose time was not measured,
or whose completion added work, sizes nothing, and one whose first rows led
only its own passes.

#### Prompts that share a command

The query-key pairs one attention layer computes bound a command's rows,
never its passes (`CommandLimits::attentionPairs`). A lane whose commands
run in passes joins only a command that does. Another ready prompt of
the priority joins the command with the fewest rows that spare it a
command of its own, all of a short prompt's, where the command's rows (a
group's or a chunk), a cut's time (G, or its leader's where that is
more), its one lane past a chunk and its attention pairs allow, and a
command holds at most `CommandLimits::indexPageLanes` lanes whose history
may hold Index pages (`scheduler.index_page_conflicts` counts the plans that
left one out for it). When the leader will finish its prompt in this
command, a joining lane can take more than one chunk only if it will
finish too. This lets short turns share the weight reads of a finishing
prompt without waiting for several chunks of an unfinished one. The rule
applies when planning the next command. It never interrupts a pass.

#### Where a command cuts a prompt

A command cuts a prompt only after whole attention tiles of eight rows
(`SPLASH_ATTENTION_TILE_ROWS`) or at the prompt's end: a joiner's rows and the
Neural Engine split's least rows round up to a tile, every other cut down to
one. A group command's chunk ends the same way: where a lane's rows run past it,
the chunk ends after the lane's whole tiles in it, up to seven of its rows
empty, which count against the command's rows (`model::chunkPartRows`). A
block-sparse target's rows attend four to a block list, whose blocks are walked
together, so a row's rounding follows which rows share its list; cut so, a
prompt's lists are those it has alone, whatever shares its commands. The split's
first step is the exception: it ends at half the command's rows
(`ops::AneFfn::firstStepRows`), wherever that cuts a lane, as the split's share
of the FFN follows the command's rows too; the split takes only targets whose
FFN layers are all dense.

#### Between a command's passes

A lane whose history holds Index pages reads that
history in each command, whatever its rows, and holds the history's staging
while it does. Every pass runs all its lanes, decode commands of any priority
run between passes as priority and the decode share order them, and only the
last commits their rows. A group's later passes come before any other prefill of
its priority or a lower one, whose rows would take the prefill memory its work
is in, but admission waits for no pass: a request that arrives meanwhile
starts at the next command's boundary, in ordinary admission and during
recovery alike.

#### When a prompt starts

Admission starts a prompt only where the next command serves it and the
prompt is overdue, or the command leaves it waiting for no other prompt: it
ends the prompt, the prompt leads it, or every lane ahead of it ends its
prompt there and none reads spilled history, so two such lanes prefill
together only as the later one leads or one is overdue. A lane reads spilled
history where it holds Index pages, a candidate where its restore brings
them, and under `--kv-spill always` every Spill lane (`Engine::laneShapes`);
a Spill lane whose pages no release took prefills as a Resident one does.
The lanes of a command between its passes count past its rows.

A start still restoring its prefix from the SSD cache runs in no command before
it lands, and a prompt it would lead then, once the prompt's first command ran
(as the prompt stands while a command is between its passes), waits for it. A
prompt that would join with the rows that spare it a command and then wait out
another's waits for scheduling, and takes no lower resident's lane, until it
leads; the requests one admission pass tries are judged together, in recovery
as in ordinary admission, and while one waits so, no suspended lane below it
resumes into the lane it will take.

#### Commands given up

A command between its passes is abandoned, nothing of it committed, for a prompt of a
higher priority than it was planned at once that prompt's command runs, its lanes
losing the passes they ran; a prompt of that priority waits for its end and batches in
the next command, so no rows it started are run again. The command yields so, whole,
to the suspension of any of its lanes too, whose others run their rows again in a
later command, and a lane of it that would yield beside one of it that ended gives the
command up in its place, which gives back the ended lanes' lanes and memory and its
captured states' buffers. Work that abandons the command takes what it holds before
memory that costs anything: giving it up costs that work nothing, and frees the
buffers of the states the command would capture; the lanes of it that ended settle
once the preparation that gave it up has returned. A start of its priority or a lower
one suspends no lane of it, so a group of a lower priority completes only in a gap of
higher work at least as long as all its passes.

A request that ends between passes, cancelled or at its deadline, stays in the command
to its last pass, which commits nothing of it, and a command all of whose requests
have ended stops at once.

#### Decode's share beside prefill

While requests of the same or a higher priority decode (a lane waiting for its
token mask is owed nothing), each prefill unit owes them decode time,
`--decode-share` times its own, before the next one runs. Under a backlog of
both, decode so takes about share / (1 + share) of the GPU's time, a third at
the default 0.5, and a long prompt takes 1 + share times as long. A cycle longer
than the time a unit owes it clears the debt and keeps nothing over, so with
many lanes, or on a slower Mac, decode takes more, up to about half where cycles
reach their bound, G. The share divides the time while both have work and caps
no throughput: under closed-loop load, where each client sends its next request
once the last is answered, the tokens a second follow from the requests answered
and the prompt rows each brings. The share moves latency, the streams' rate
during a prompt against the prompt's first token, and throughput only through
decode's width, a larger share running narrower batches.

A decoding lane left out of a plan for its memory, as after its conversion to Spill,
is owed decode time too: while the prefill owes it, the next unit waits for that
memory where the lane has not decoded since the last unit began, whose gap the unit
would hold a second unit of, and the wait works the debt off as the lane's decode
would (`Scheduler::waitsUntil`). It ends at the latest once the last unit has ended
for as long as it took, or for G where it took longer, as the whole command that ends
a decoder's own prompt does: a time set as that unit ends, so the wait lasts once for
a unit, whatever commands run meanwhile, and ends with the lanes it is for (the engine
asks for its wakeup only while a unit waits). Memory that lands during a unit makes
the lane wait for the unit's end, so a wait as long as the unit moves the lane's next
decode by a whole unit, which memory landing that late would have cost it anyway,
where a shorter wait the memory outlasts adds itself to the lane's gap. Nothing the
engine measures tells beforehand how long the memory takes: the SSD cache keeps no
write rate, and a claim's wait does not follow what it lacks. In random engine-sim
runs at tight memory a stream's longest pause at a conversion was 668 to 694 ms with
the wait and 967 to 1,068 ms without it; with the SSD cache writing at a tenth of its
rate the results were mixed. These policies do not extend client deadlines.

### GPU share

A Mac that serves for long grows loud: on a 64 GB M5 Pro MacBook Pro, one client
decoding Qwen4-35B-A3B takes the fans from 1,400 rpm to 3,400-4,000 within three
minutes, while macOS still reports the thermal state `nominal` or `fair`. The
engine's GPU share (`--gpu-share`, `POST /v1/gpu-share`, `Engine::setGpuShare`),
a whole percent from 50 (`kLeastGpuSharePercent`) to 100, trades speed for
power and fan noise. Below 100 percent each prefill or decode command owes
a pause of its duration times `(100 / share − 1)`. Once the commands owe 50 ms
(`kGpuSharePauseMilliseconds`), the engine holds admission and planning
back for all they owe. Every lane shares the rule. The engine times a
command from its plan to its retirement, including waits for the server's
masks (`ConstrainedDecodeTicket`) or the SSD cache's reads. Starting the
clock after any preceding pause keeps the pauses from compounding. The
model's cost samples (`StepCosts::observeContext`, `CostLine::observe`)
also start after the pause. Warmup runs at full speed. The selected share
takes effect at Ready, as a `GpuShare` frame sent before Ready does.

A decode command can retire with its draft-ahead tail still on the GPU.
A command that continues the tail adds to its GPU time
(`model_timing.decode.*_gpu_ms`) only the part of the tail's run before
the command's own first buffer starts. GPU time can overlap the quota
pause. It excludes any idle gap between the tail and that buffer.

The loop wakes for a pause's end on a millisecond timer, a little late; the
lateness is credit, up to 50 ms, that the commands after it owe less. An engine
with nothing to do pays what its commands owed as it idles: a request that comes
sooner waits for the rest, and idleness earns no credit. A change of the share
ends the pause in effect and what was owed. At 100, the default, nothing is owed
and no command waits: a branch at each retirement and at each tick with nothing
to do is all it adds, and the same greedy replies give the same tokens as
before. Host steps spin at every share ([Host steps](#host-steps)): with their
spins off below 100, the same shares ran with the same fan speed and power.

A pause after every command would fall short of the share: each, a few to 25 ms,
ends about 2 ms late, and a command after an idle GPU runs slower. Decoding
Qwen4-35B-A3B on a 48 GB M5 Pro MacBook Pro, 75 so ran at 68% of the speed at 100
and 50 at 46%, against 76% and 49% with pauses once 50 ms are owed.

Qwen4-35B-A3B UD-Q4_K_M decoding for one client, the share changed while it
decodes, once raised 50, 75, 100 from a cool Mac and once lowered 100, 75, 50,
each for 2.5 to 5 minutes, over its last 45 s, and on the MacBook Pro once 50
alone for 11.7 minutes from a cool Mac (macOS 27); the decode speed is
against 100 in the same run:

| Mac | Share | Decode | Fans | GPU power | System power | GPU, hottest sensor |
|---|---|---|---|---|---|---|
| 48 GB M5 Pro MacBook Pro, High Power | 100 | 1 | about 7,500 rpm, reached in 2.5 minutes from the floor | 24-25 W | 78-80 W | 92-96 °C |
| | 75 | 0.73 | 5,000-5,300 rpm after 3-5 minutes, from 2,400 or from 7,500 | 18 W | 64 W | 85-91 °C |
| | 50 | 0.49 | 2,410 rpm, the floor, for the first 3 minutes; 4,100-4,300 rpm after 7-11 | 12 W | 47-48 W | 77-89 °C |
| M5 Max Mac Studio | 100 | 1 | 1,000-1,010 rpm | 30-32 W | 105-112 W | 62-66 °C |
| | 75 | 0.72 | 1,000 rpm | 21-23 W | 83-90 W | 57-59 °C |
| | 50 | 0.46-0.48 | 1,000 rpm | 12-14 W | 63-68 W | 51-54 °C |

The GPU's power follows the share. Whether the fans follow depends on the Mac:
the Studio's stayed at their floor at every share, while the MacBook Pro's
follow the heat: a lower share slows them by about a third at 75 and 45% at
50, and delays their rise, but leaves them off their floor in a long decode.
The pauses are what the commands owe, within 3% (`gpu_share.paused_ms` against
`metrics.decode_cycle_ms`), and the speed follows the share as far as a
command after a pause runs as fast: on the Studio they took 8% longer at 75
and 11% at 50. Every share gave the same tokens.

The engine and the server refuse a share below 50, and the app offers 100, 75
and 50 alone (High Performance, Balanced, Power Saver). Below 50 each command owes more than its
own time, nine times at 10, and the share buys less: at 10 the GPU idled so
long before each command that it took 23% (MacBook Pro) and 41% (Studio)
longer, and 10 decoded at 8% and 7% of the speed at 100. A request cancelled
while its prompt shares a command in passes with other lanes ends with that
command's last pass (`PassCommand`), so the pauses between the passes delay
its end too: at 10 by about 18 s after 2 s of passes, at 50 by as long as the
passes took. And 50 already halves the GPU's power.

Pacing is the one measure that works the same on every Mac without sensors or
root: fewer lanes, smaller prefill chunks or other formats change what a
command does, not how much of the time the GPU works, and the Neural Engine
takes part only in a dense model's long prompts. A cap on the rows a decode
step verifies would cut each command's work instead, at the cost of accepted
tokens.

### Resource waits

Memory recovery waits are bounded:
after a suspension, new work waits for resident requests only while memory is
still short, and at most for the 30 s resource wait; suspended requests then
resume first, each within its own resource wait. A request of a strictly higher
priority than every suspended request waits for neither. A resource wait's limit
restarts whenever a lane of the command in flight was submitted before the
waiting request, whatever it holds, or was admitted before the refusal the wait
records and competes for what the request was refused (`Engine::tick`). The
refusal recorded is the latest while the request has no lane (a refused start
or resume, or its suspension), so a waiting start or resume counts the
competing lanes admitted before its latest refusal; for a lane in service it
is the first. Any
lane competes for memory. For the SSD cache's quota a lane competes while it
holds some of it by its own count (`Cache::holdsActiveKvQuota`): a Spill
commitment, or a block of its chain with a copy, which every lane holding the
block counts, even one whose end returns none of the quota because another
lane holds the block too. A lane that holds none of the quota extends a quota
wait only if it was submitted before the waiting request. The rule is wide on
purpose: the lanes it counts may still return what the request needs, and a
refused Spill start needs memory as well, since a later attempt may place it
Resident once memory returns. Rules narrowed to the lanes whose end returns quota
failed requests at the limit that this one completes: a Spill start that fit
Resident once memory returned, a start whose quota holder a higher priority
kept from running for a while, and requests that suspended and resumed each
other in turn.
The wait fails at its limit once a whole limit passes with no such lane in
flight; the request's own deadline, its `timeout` or `--request-timeout`,
applies throughout.
Readiness does not guarantee that a request-sized allocation fits. A request
that cannot fit even alone, after every cached prefix it may take was evicted
and the expert store shrank to its floor, fails with `capacity_exhausted`
(`Engine::capacityExhausted`), naming what it could not allocate and, where
the cache still holds prefixes its claim did not take, how many pages, then, as
every end for want of memory does (`Engine::memoryShortfall`), its lane's
mode, phase and tokens and the Metal memory outside the backend's buffers
(`MemoryGovernor::untrackedBytes`), only for a Spill lane why its KV gave no
more memory back (the SSD cache took no more of it where it takes no writes or
owes copies no write started, `Cache::takesCopies`; otherwise even a release down
to its floor does not cover what it lacks). Beside its sentence the failure says what the
request lacked and the prompt tokens that holds it now (`CapacityShortfall`
on the Error frame: for a Resident lane its KV and the free blocks beside,
less the rows its decode step verifies; for images refused before their
request takes a lane the plan's KV beside their vision memory; for a start
refused at the SSD cache what memory or the quota holds), by which the server
answers 400
`context_length_exceeded` with that limit's advice; retrying it fails the
same way.

## Sliding windows

A target whose layers include sliding-window ones (`kv::Layout::windowTokens`,
over the layers `windowedLayers` names) pages every layer, and a row of a
windowed layer reads only the `windowTokens` keys before its own. The pool
has one page size: a page holds a slot for each layer no window bounds
(`Layout::pageSlots`: 8 on Inkling-2-Mini, 14 on Flint, 528 KiB and 462 KiB
in int8). A block's base unit is one page of those layers; its window unit
is `Layout::windowUnitPages` pages that hold the windowed layers in their
regions' order, taken and given back together, the last padded where they
do not fill it (Inkling-2-Mini 5 pages, exact; Flint 3, 7 of their 42 slots
unused). With `--kv-format q4_gs32_zpf16`, one Muse Glimmer page fits
13 full-attention layers in 4 bits or four windowed layers in BF16. Its
39 windowed layers take ten such pages per block. A page a window unit frees
can serve a base unit and vice versa. Only the pool and the lanes'
tables see pages; the block tree, its counts and the SSD see a block's two
units (`KvCache::Block::page` and `window`). A lane has a page table per page
of a block (`DecodeTensor::PageTable`, one after another): the base pages'
and one per window unit page, which holds by logical page the j-th page of
each block's window unit (`ModelBatchItem::windowTables`). Each layer's
dispatch binds the table of the page that holds it (`Layout::blockPage`) and
its slot's placement (`PageStorage::layers`), so no kernel changed, and the
decode's path commit runs once a table, over the slots that page holds
(`Layout::usedSlots`).

A block's window unit has a lifetime of its own. A cached state needs its
tail, the `windowPages` blocks that end at its block (`Layout::windowPages`,
16 for a 512-token window, 32 on Inkling-2-Mini), since a request resuming
there reads them whole. A point's window K/V is in memory as units or on the
SSD as window parts. A block holds its unit exactly while it is resident and
the tail of a state with a RAM copy holds it, or the tail of a state with a
disk copy does while the block's copy has no window part (the window K/V not
written yet), or a transfer moves the unit; a lane holds the units of the
blocks its window reads, as it holds any page, and a unit nobody holds is free
at once, its pages serving any other unit. So a cached block costs its base
page (528 KiB on Inkling-2-Mini, 462 KiB on Flint) and its unit only within a
point's tail in memory (3.09 and 1.80 MiB a block with it), a point in memory
costs its state and the units only it holds, and a point on the SSD its state's
copy, its tail's window parts and its chain's base parts, and no memory once
those are written. The memory plan prices one
request's KV as its lane holds it: its floor of blocks whole, its window's,
those its command writes (a prefill chunk's 64, or a streamed group's where
the routed experts stream) and one more (`kvWindowFloorBlocks`), and past them
each block's base page, all in whole extents of the one page size;
`memory_plan.budget.kv_window.floor_pages` reports the floor in window pages.
The tails of the points the cache keeps are cache, not counted there. The cache
(`CacheWindowPolicy`):

- Counts on each block the RAM copies whose tail holds it and, apart, the
  disk copies (`KvCache::countRamState`, `countDiskState`, bounded walks;
  `kv.window.pinned_blocks` reports the blocks a tail holds and
  `window_units` those that hold a unit). A resident block that comes to
  need its unit takes it, from the lane that publishes or promotes the
  state; one that needs it no longer gives it up once no transfer moves it.
- Publishes a state only where each block of its tail holds its unit or
  takes, in the same step, the unit of the publishing lane, which holds the
  block's base page with the unit's pages in its tables: a base page and
  its unit are written and taken together. The units go with the
  publication down to the pins (`Cache::TailHold`, `tailUnits`,
  `KvCache::countState`; `kv.window.refused_states` counts the states
  refused). A unit whose last pin leaves inside a publication is given up
  as it ends (`KvCache::DeferredReleases`): a publication to the SSD makes
  room for its write before it pins its tail.
- Lets a lane's command read its window: as it grows and at each cut the
  lane lets go of the units of the blocks its window has passed,
  `windowPages` blocks before its published blocks end, one step a block,
  each table entry absent before its pages go (`Cache::leavePassedUnits`,
  `kv::kAbsentPage`). Its growth lets them go before it takes its new
  blocks, so a prefill's next chunk holds no unit of the last beside its own
  and the lane stays within the floor the plan prices. A lane that resumes
  at a state holds the units of that state's tail and none before it.
- Gives a block the page of a writer that computes it again, once no
  transfer moves the block's (`KvCache::insert`, `kv.window.upgrades`),
  rather than moving the writer onto the block's page as a writer of another
  layout does: K/V another command computed can differ in its last bits, and
  the writer's later rows' windows read the page beside its own command's.
  Requests that hold the old page keep it until they let it go, and the
  block's copy stays as one of another command's K/V.
- Releases states for their tails' units in the walk's Tails phase, after
  the checkpoints, the dead leaves and the history that leaves with no write:
  superseded history of any tier, then the points behind the running lanes
  but each lane's newest, by recency (`Cache::nextTailRelease`), each only
  where its release helps free a unit no lane holds. Every claim's walk
  reaches them: a lane's plan prices no tails, so a lane at the wall reaches
  its plan's length only by the tails behind it.
  Each release takes its state in the one release mode
  ([above](#replay-points-and-checkpoints)), which only a walk that writes
  and waits takes where it writes. A point on the SSD alone whose tail holds
  a unit leaves for it, with its copy, where its copy does not stay
  (`Cache::copyStays`): history, and every point where the tier takes no
  writes; else its units, once no lane holds them, whoever holds their base
  pages, go as a reclaim writes their window parts (`Unit::Unwritten`,
  `KvCache::unwrittenUnit`), or with those points where the tier cannot take
  the write. What a release frees is what its count counts
  (`KvCache::freedBy`).
- Keeps states as it does for every layout (`Cache::superseded`): a state is
  history once, down each path below it, the nearest ordinary state a later
  request went on from is the only one, past which a later turn resumes. Such
  a state counts only if a request went on from it: an ordinary state lies
  below it, a running request's chain reaches it and it is not the replay
  point that request uses, or it is a head; a request's last point alone,
  running or finished, supersedes nothing, as that request may be a side
  question, a retry or an edit, or its next turn may leave its prompt before
  the end (a message after the last user message that the next turn's
  history drops) and resume above it. Two such states are
  conversations that part below it, and a running request that has reached
  none still resumes from it: either keeps it. A reply's end no prompt has
  rendered through supersedes nothing and keeps its prompt's replay point,
  where a repeated turn resumes; it is history itself once a prompt left its
  reply another way, by a block a prefill published beside one of the
  reply's (in the block the reply shares with its prompt,
  `Cache::noteReplyStart`, one that holds the prompt's tokens too). A
  prompt's head (`Cache::noteHead`) is history only behind a deeper head
  alone, a system message that grew, and on a persistent tier a point a
  restart takes back only behind a point whose copies landed whole.
- Writes a block's copy from its pages in parts, each in a file of its own:
  its base part, the layers no window bounds from its base page, and its
  window part, the windowed layers from its window unit's pages without the
  slots that pad it (`kv::SlotFormat`, `kv::Component`). A copy holds what
  its block holds: a block without its unit is written its base part alone,
  one with it both, and a copy whose block gains a unit gains its window
  part (`Cache::copyParts`); a window part outlives its unit, and one no
  state's disk copy needs is the first copy a full quota gives up. A copy
  ahead writes a point's state and its chain's base parts, and on a
  persistent tier, whose restart needs them, its tail's window parts: a
  durable point has landed once all three have (`Cache::pointLanded`), and
  the one before it stays a point until then. A restore reads each
  disk-only block's base part, and the window parts of the resumed state's
  tail, a resident block's into the lane's own unit pages
  (`Cache::startUnitRead`), which the block takes if a RAM copy's tail comes
  to hold it. Each part has its own slot, bytes of
  the quota and of the write budget, and presence. Both parts' labels carry
  the block and a serial no other copy has, a part added later its copy's
  (`KvSlotLabel`), by which a start pairs them; a window part alone, which a
  crash before its base part landed leaves, stays behind, and so does a
  state whose tail holds a block without its window part; a window part no
  state taken back needs is given up.

## Disk tier

The tier holds cached request states (GDN cell plus the draft's context
window) and KV pages.
RAM and disk copies share the same block tree and recency order. Restoring a
prefix keeps its disk copy, so its next eviction needs no write while that copy
remains cached. The KV tier takes no Metal memory. The state staging buffer,
one state, is a buffer of the backend's like every other: resident, and set
aside by the memory plan within `--max-memory` when the tier starts. It is
held but where the tier takes no cache write for long (`SlotFile::stagingState`,
the model pool `state_staging`): once the write budget is spent or a file
stopped taking writes, its cap falls to zero and the ledger's next control pass
gives it back (a pool holds nothing above its cap), once no write reads it, so
states and KV take its memory as with no tier and a spent budget costs state
memory nothing. A limit below a state's slot keeps it: the limit follows the
volume's free space and may be back at the next reading, where a buffer given
back waits for memory to return. Staged writes (an evicted state's offload, a
state written from its lane) need it, and none starts without it; a write in
place (`CompositeState::persist`) needs none. While the tier takes writes
without the staging, an evicted state is written in place: its RAM frees once
the write lands, so only a claim that can wait takes it, and no claim drops a
state the tier would take, but at macOS's critical pressure, where every claim
does (`TakeRights::unwritten`): the memory is owed now, and the writes would
return it one state at a time. When the tier
takes writes again the ledger's growth takes it back as it regrows any pool,
from free room or from cached units that free now with no write, a quiet period
after the last request went short of memory; refused, it stays out and the
tier stages nothing until a later pass. On the 35B at a 36 GB studio the
staging is 19.6 MiB, the third state buffer two conversations taking turns
need. A quota too
small for one state leaves the tier disabled and sets nothing aside, and so
does the automatic quota where the plan has no room for the staging beside the
model and the requested context, so a start the staging would fail goes on
without the tier, and where the plan refuses the Neural Engine split beside the
staging but not without it (`aneFfnRefused`): the split wins. The disk plays no
part in a dense target's plan, so it changes no start's context; a block-sparse
target's first start takes its room for active KV into its context
([memory and context](server.md#memory-and-context)). The server's relaunch of the
engine decides the staging as its first engine did and keeps that engine's
context ([Neural Engine prefill](#neural-engine-prefill)). The tier's files
open after the plan, where the disk takes them; where none open, the tier turns
off and the staging the plan set aside stays unused. The automatic quota opens
them only on a volume with room for the tier (`automaticDiskRefusal`, reading
volumes through `RuntimeResourcesConfig::diskVolume`): the temporary files',
where it goes without a persistent cache or whenever the root cannot be used,
and a persistent tier's root, with the root's caches nobody holds counted as
the tier's, since the tier may take their place. A root that refuses, or whose
open fails, leaves the tier temporary files if their volume takes it. A
relaunch whose plan spills takes temporary files on any local volume it can
measure, whatever room it has: the first engine's context it keeps may rest
on the tier, and each request's commitment checks the room
(`Engine::admitSpill`).

### The volume's room

The volume sizes the tier only once its files are open, before a persistent
tier takes anything back, and again at every control pass and whenever a write
finds the volume full. From the second measure on the volume is read in the
background on the engine's SSD readers, while no step waits for reads
(`SsdReaders::start`), so that the loop keeps answering status while a volume
does not answer: a measure sets the limits from the reading that landed since
the last one, if any, and asks for the next unless one is under way. A network
share held these calls for over 2 s while the tier's readers were busy on it.
The engine's exit still waits for a reading under way, so a volume that holds
one holds the exit until the server kills the engine (`supervision::kStop`).
`DiskSpace` reads the volume through
`RuntimeResourcesConfig::diskVolume`, the probe the automatic quota reads
volumes with before the files open, for the folder they opened in, a
persistent tier's root, else the temporary files' directory, its links
resolved as they opened, so that a measure after the folder went still reads
the volume that holds them.

`DiskSpace` sets the budget's limit to min(quota, max(0, available + held -
floor) / 4) for the automatic quota and to min(quota, max(0, available + held -
floor)) for a size, held being the blocks the tier's files take (`st_blocks`).
The KV of requests in service, the copies of the KV they hold and the
commitments of spilling requests, may use the latter under either
(`DiskBudget::activeLimitBytes`, [KV on the SSD](server.md#kv-on-the-ssd)). The
tier's own writes and punches move bytes between available and held, so they
leave the limit where it is, while space anything else takes or frees moves it
by a quarter, or for a size by as much.

Several automatic tiers on one volume each settle at (available - floor) /
(tiers + 3) of what was available before them, and blocks a local snapshot keeps
when such a tier frees them cost it at most a third more than it freed. Tiers
with sizes on one volume take its room in turn, down to the floor, with no
margin above it: while a local snapshot keeps the blocks such a tier frees, each
copy it writes in place of another takes what it stores of free space, and the
copies a measure then has it give up free nothing, so free space can fall below
the floor, as far as a full volume, before the tier has given up every copy it
holds or the snapshot goes. A limit below what the tier holds is met at the next
control pass by giving copies up in the order a full quota replaces them, never
a copy in transfer or the only copy of a state in use, and a limit below what a
copy takes makes no room for it at all. Off a local volume, or one that cannot
be measured, the quota is the limit.

A persistent tier's limit bounds its whole root, and the tier may use all of it:
the other caches nobody holds, listed again at each reading
(`CacheDirectory::idle`), count among what it holds, and while the root holds
more than the limit, as the tier grows or the volume shrinks, the reading
removes them on the SSD readers, oldest first, before any copy of the tier's
goes. One another process holds is that process's to count, so tiers on one root
at once each keep their own limit. Listing takes each cache's lock shared, and
removal takes it alone, so that tiers listing one root at once each count every
cache nobody holds: a listing that took the lock alone would hide the cache from
the other tier's reading, and lower that reading's limit wherever the volume
sets it. A persistent tier's quota is 64 MiB less than given, the most the
server's `splash-replies` in its directory takes.

A write that finds the volume full (`ENOSPC`, `EDQUOT`) only reports it. At its
next poll of transfers with no reading under way, once the writes that landed or
failed are collected, the engine asks for one, and it sets the limits from that
reading at the first poll after it lands (`DiskSpace::fullReportWaits`). A
volume that shows room above the floor, or one the tier does not follow, met a
limit the measure cannot see, or filled and freed again before the measure. The
first such write changes nothing; from the second on, the limit is capped at
what the tier holds then, its live slots, for the rest of the process, and each
such write lowers the cap again. The files go on taking writes, so the tier
keeps serving and replaces copies within what it has; only a write that fails
for another reason stops a file.

### Write budget

The write budget, set only by `--max-cache-disk-writes`
(`RuntimeResourcesConfig::cacheDiskWritesPerDay`), is a token bucket in the
disk budget, counted at submission in the host pages each write of either
file stores. Without it the bucket has no rate and admits every write, so nothing
below is ever held back. It is the process's: each start begins with a
quarter of a day's. It is a cap on the cache's writes: one gate on the
engine thread (`DiskBudget::admits`), open until a write overdraws the
balance and then closed until the balance is back at an eighth of the burst
(`kReopenShare`, 45 minutes of refill at any budget), so that a spent budget
is a read-only spell that reopens with writes worth making rather than one
write each time the refill brings the balance back to zero. It is read by
`Cache::takesCacheWrites` before every KV write the cache starts, a demotion,
a window part's write or a restore point's copy, and by the state's admission
probes (`CompositeState::canOffload` and
`canPersist`, `Model::canSnapshotToDisk`), never by a reservation, an acquire or a write, so
a write the engine admitted is never refused for it, and the cache overdraws
the budget by one write at most. While it is spent the tier takes no cache
write, whatever the state's class or use: the cache keeps to memory as it
does with a file that stopped taking writes, so an evicted state is dropped, a
leaf a state on the SSD needs is not demoted and goes with the disk subtree
that needs it, a unit kept for the window part of a point on the SSD goes
with that point, and `Cache::persist` reports the tier busy, before it writes
anything of a point and before each page of its chain; it refuses a point for
a file that stopped taking writes, or one larger than the room it may take
(below). Copies on the SSD stay readable. Only a Spill request's writes pass, which its admission paid for
(`admitsSpill`). The budget refills on the awake clock; a clean stop refuses the
points left while it is spent, but waits for a state it admitted before.

### Restore points copied ahead

Restore points get their copies ahead of need (`WriteBehind`,
`Cache::persist`), so that a reclaim later frees a cached conversation at once
rather than waiting for its writes: an ordinary state published or reused at
least 2048 tokens deep.

A temporary tier copies one 10 s after its publication, unless an ordinary state
on its only branch below supersedes it by then, its conversation having gone on.

A persistent tier copies by progress: a point falls due at once when it is 2048
tokens deeper than the deepest point of its chain a restart would take back or
being copied (`Cache::deepestTakenBack`, found again when that one is gone, a
point lands or a copy its chain holds is given up or lost,
`Cache::takeBrokenCopies`), and its copy goes on though its conversation does,
its chain being a prefix of the next point's. A crash then loses what lies past
the last point whose copy landed ([how much](server.md#persistent-cache)); the
point being copied is a base before it lands. A point short of a stride waits
for a clean stop, the queue keeping only those still newest. It copies a head's
state at once while it stays ordinary, as new conversations start from it
whether or not its own went on.

The pages of its chain that have no copy are written first, root first, at
most a quarter of the KV writes in flight (`WriteClass::Persist`), and its
state last, once every page's copy is under way, from its own buffers, which
stay in RAM, out of every eviction order until the write lands. Points are
copied one at a time, in publication order, those that wait passed over.
Nothing else is copied ahead, as each costs more to write than to lose: the KV
past a point, which no state restores through and a reclaim drops first, a
shorter point, which recomputes in less time than its state takes to write, and
a checkpoint, which a reclaim takes first.

A step of a point starts nothing while the tier serves what is needed now, a
restore that waits, a reclaim's demotion or a Spill request's write through, and
goes on when they land, which wakes the engine, nor while a request the engine
retries next, a lane of the priority that runs or one admission tries next,
waits for memory on its way back, up to the resource wait's limit from when it
first awaited it, so that the request, not a copy started as that memory lands,
takes the state write next. A demotion or write through started meanwhile waits
on the KV file's worker behind at most the copies in flight, a quarter of the
tier's writes, and a state a reclaim writes waits for the point's, the one state
write in flight, as for any other.

### Demand for a temporary tier's copies

A temporary tier's copies serve reclaims alone, so they wait for the memory's
demand (`WriteBehind::run`), while a recent claim reached cache that a copy
would have let go at once, and a point is copied only while the cache's victims
that go at once, waiting for no write to land (the state the idle staging buffer
writes among them), with what the copies ahead in flight let go once they land,
the KV only the state they write holds among it, hold less than that (the
cache's walk, `Cache::peek`). Write-behind asks for no wake-up: an idle engine
ticks twice a second, with the control pass's timer. The demand is the larger of
twice the KV the lanes' next commands add and what a pool's last growth lacked,
one growth unit (a 1 GiB store chunk) at most; a waiting claim adds nothing, as
write-behind stops while one waits.

A claim reached such cache when, within `kCopyDemandSeconds` (60 s), a `free()`
reached cache that frees only once its write lands, a KV leaf a state needs
without a copy while the tier takes writes or a state whose write waits for the
one in flight (`MemoryLedger::copyDemand`), whether it wrote it, waited for it
or passed over it; what leaves through a copy it has counts for nothing, nor
does a state the idle staging buffer writes, which frees at once, so the copies
stop once claims find what they take copied. Without that nothing is written
ahead.

A point that waits for demand keeps its turn while it stays its conversation's
newest: a publication meanwhile drops the queued points their conversations went
on from or that are gone (`Cache::newestPoint`), so that demand, once it comes,
finds no backlog of superseded points. There a point also waits while it is in
use, as its request holds its chain and may go on from it, and its copies take
only the room the quota has free beside the other copies and the commitments of
Spill requests, giving up no copy: the redundant copies a full quota gives up
hold what reclaims take before such a point, and the only copies what RAM no
longer holds, while the point may never leave RAM. A point that room cannot hold
is refused, and once the quota is full a reclaim writes what it takes, as for
any victim without a copy, in the one replacement order below.

### Room for a persistent tier's copies

A persistent tier copies its points, whether memory has run short or not and in
use too, so that a start after a crash takes them back, makes room for it only
from what is worth less than a copy of what memory holds: window parts no point
needs, copies no state needs, history and then the point only the SSD holds that
no request has used for six hours (`RecencyTimeline::kIdleMilliseconds`), never
a copy of what memory holds nor a point used since (`nextDiskReplacement`'s
`ahead`). A point that finds no such room is refused and asks again at its next
stride; had it taken a resident conversation's point, that conversation's next
stride would have copied its chain again whole and taken another's, so that
conversations taking turns at a full quota rewrote each other's chains without
end (on Inkling-2-Mini at a 7G quota 96 % of the pages copied ahead had been
copied before), however long each takes to return. The six hours tell a
conversation that ended from one that comes back: on a quota full of ended ones
a point would else be refused for as long as the process runs, and a restart
would take back those and not the ones in use.

Write-behind notes the recency order's value each minute, by the awake clock,
and names the one of six hours ago (`RecencyTimeline`, `Cache::idleSince`), so
an age is never overstated; what a restart takes back was last used at a time
nothing records and is idle until a request uses it, so a quota that was full
turns over from the start. A demotion keeps an idle point until the copies of
what memory holds are gone: it would cost a hit, and they are only written again
as memory lets their pages go.

Each copy a point writes counts as used as it is written
(`KvCache::refreshCopies`, as a restore does): by their blocks' publication the
first copies of a conversation that began hours ago would be the oldest, and the
next demotion would break the point just written.

`Cache::persist` copies the chain first
and the state last, so a refused point leaves no state copy, only copies of
resident K/V that its next attempt goes on from, and an attempt that finds no
room writes nothing. A conversation whose point is refused keeps its older
point, or none, until there is room, which the console says once
(`quotaFullAhead_`). It
refuses one larger than its limit, counting
each of its copies at what its slot takes, those still to write by what their
pages hold (`Cache::pointFits`).

### Copies at a clean stop

A clean stop writes a persistent tier's waiting points, the newest first, for up
to 6 s (`supervision::kFlush`), then gives up the KV copies no state needs and
the window parts no point's tail holds (`Cache::closePersistentTier`), which the
next start would leave behind, for up to 2 s (`supervision::kDrain`: none goes
and no punch starts past it, which `SlotFile::seal` holds the file's worker to;
the next start frees those left): the blocks a Spill request wrote through past
its point, and what is left of the chain of a point the full quota gave up. The
copies under a state only memory held, a refused point's chain among them and
the chain of a point whose state the 6 s did not reach, go only as later writes
need room, and after a stop the next start leaves them behind. A temporary
tier's copies go with the process.

### Writes of a reclaim

Apart from the copies ahead, writes happen when RAM reclamation selects a victim
without a copy. States copy through one staging buffer, freeing their RAM
immediately, or, while the tier holds none, from their own buffers, freed as the
write lands. KV leaves needed by a state on them or below them are written
straight from their extents and released after the write succeeds; only then is
the block above such a leaf a leaf. A chain whose newest blocks have no copy
yet, as a finished request's prompt past the chain it restored, so leaves RAM
one write at a time, and an allocation refused meanwhile waits for each write.
Unneeded tails are dropped without writing, before any state, together with any
disk copies below them. Writes run on their file's IO worker. A KV page's slot
holds the page's K/V and index as it is written, its regions in their order. A
KV page is restored by the engine's SSD readers (`SsdReaders`), which read what
the page's form holds, its index alone or the whole page, with one aligned read
into memory of their own, and scatter it into the page; the restores asked for
between two submissions (`KvTier::submitRestores`) go out together, index
restores on every reader and whole ones on at most
`KvPageTier::kWholeRestoreReaders`. A state is restored on its file's worker.
Either way the transfer runs beside whatever command the model runs: a cached
page is never written by a command, and no command uses a page before its read
has landed. While a step waits for SSD reads (streamed experts, PLE rows or
spilled KV), each 1 MiB of a write waits for them, at most 2 ms, unless a read
queued behind the write on its file's worker would wait as long
(`SlotFile::Options::deferWrites`). At most 64 KV writes are in flight
(`KvPageTier::kWrites`): restore points' copies ahead a quarter of them and
spilling requests' write-through half, so that neither starves the demotions a
reclaim needs, which may take the rest. When the tier takes no more, leaves that
need a write stay until a transfer lands, while leaves whose page frees without
one still go.

A state with no available RAM cache slot can be written directly from its lane.
When every state in RAM is in use and no cached KV is left to take, a replay
point takes the slot of the oldest by writing that one out, and goes
unpublished while the staging buffer is busy.
Rolling checkpoints replace the least recently used copies like any state, so
a suspended request keeps its progress when the quota is full; they retire when
replaced; a prompt's last stays. A refused restore waits and retries as any
queued start does, its prefix kept, and can end at the resource wait's limit
rather than start cold; a lone start gives its state's lease up only when
nothing else can free memory (`Engine::judge` fails), and its start then
restores what the cache still holds and reports a state its claim took as
lost; one whose images would not fit without that state fails instead, the
state left cached ([memory rules](#memory-rules), 9). Matched KV restores
start from the root toward
the selected state, in that order as the tier takes them, with the state read
alongside. Cancellation drops unsubmitted, unshared reads; submitted transfers
drain before their buffers can be reused. Restored states remain usable even
when there is no room to promote them into RAM cache. Promotion takes only the
RAM of a state that keeps a disk copy.

### Files and slots

Two files share one quota for live slots, one of KV copies' base parts and one
of states, and a layout with a sliding window has a third, of its copies' window
parts. With `--persistent-cache` they are `kv.slots`, `kv-window.slots` and
`state.slots` in the cache's directory, each beside a file of its slots'
records, and stay for the next start. Otherwise, or when another process holds
that directory or it cannot be used, they are temporary
(`$TMPDIR/splash-cache-*`), unlinked as they are created and gone when the
engine exits. A file's slots are all the size of its payload in host pages, a
state, a block's base part or its window part, each at its index times that
size: what a slot counts of the quota, what its write stores and what the write
budget charges. A freed slot stays a hole (below), so a file's length can pass
the quota while its blocks stay within it. The volume does not leave a hole by
itself: APFS allocates the gap before a write that lands past what the file held
(gaps of 1 to 16 MiB were filled, one of 32 MiB was not), so a write past the
end of what the file's slots hold returns the hole before it
(`SlotFile::Backing::stored`, one `F_PUNCHHOLE`, 14 to 43 us). Nor does it keep
a hole at the file's end: a write into one has all of it allocated up to the
write, so when the last slot that holds blocks is freed the file ends with the
one below that does (`SlotFile::Backing::released`). With both, each slot's
extents on the volume are its payload's host pages, slot by slot: in a 3 GiB
cache of 6,417 Flint pages, `SEEK_DATA` and `F_LOG2PHYS_EXT` map 3,202,039,808
bytes of the KV file in 8,175 extents, as many as its slots count. The file's
`st_blocks` ran 0.5% above that, and all of the difference lay past the file's
end, where the cache writes nothing. APFS allocates ahead of a file that grows
by writes spread over time, and keeps those blocks after the file closes until
it drops them on its own; a truncation to the file's own length or an `fsync`
leaves them, cloning the file drops them. In that cache they were up to 15.8 MiB
past the KV file's end; a file that a few large writes grow keeps more for its
size, up to 6.5% of its length measured. No bound is known, as what APFS keeps
follows how the file grew. No slot holds them, so the quota does not count them
and the cache cannot give them back; the limit's rule, which reads the files'
blocks (`DiskSpace::measure`), counts them as the tier's, as it counts the
records files (1.2 MiB beside the Flint cache's 3 GiB), which hold no slot
either.

### What a full quota gives up

A full quota ranks each copy by what giving it up loses, alike on either tier,
the oldest first within a rank by its conversation's last use
(`Cache::freeDiskSpace`): 0, nothing: a window part no point needs, a KV copy no
state in memory or on disk restores through; 1, a rewrite or a far go-back:
history and the copies of what memory holds, state or KV, in one order; 2, a
hit: a point's only copy, its state's, after which the KV on the SSD only that
point restored through needs nothing (rank 0); 3, a request: the only copy of a
state in use. A state on the SSD is history only where a deeper state of its
chain supersedes it and holds an SSD copy itself. A write takes room only from
what is worth less than what it writes, its worth the rank of what it writes and
its last use (`Cache::writeWorth`): a persistent copy ahead from rank 0, history
and then the only copy of a point idle for six hours and used before its own; a
demotion or a state's write of a point from ranks 0 and 1 and the points used
before its own; a write sparse history makes of history, the state's and its
window parts', from rank 0 and the rank-1 copies used before its own, never a
point's only copy; a Spill lane's active KV, and the limit as it shrinks, from
every point; a copy in use from rank 3 too. With nothing worth less left the
write is refused and its item leaves without a copy. What a queued or running
request restores from, the resume point and every block of a wanted chain are
never given up for a copy; only a running lane's active KV takes them. A copy
that holds the only window K/V of a point on the SSD is not redundant: it goes
with its point. While redundant copies went before all history, their pages'
rewrites were 51 to 68 % of a full temporary quota's writes on the dense models.

A request's restore refreshes, root first and on either tier, each block of its
chain that holds a copy and each state copy on it (`KvCache::refreshCopies`,
`StateCache::refreshCopy`; a use otherwise touches only the tip, and an interior
block kept the recency of its publication, so this order gave up every
conversation's oldest-published root first and a demotion broke one point after
another): the order then consumes the chain of the conversation used longest ago
before it touches another's, and a head conversations share stays newest. It
costs 0.17 ms for a chain of 3,100 blocks with copies and 0.49 ms for 8,100
(M6), once per request; the leaf orders, which read the tip, and memory's orders
of states are unchanged. Without the state copies' refresh a state copy kept its
publication's recency while its chain's KV copies took each use's, so the state
copies of every point were the oldest and one demotion gave them all up. A copy
under a state in memory is never one no state needs, whether or not that state
has a copy: it is the write memory saves when it lets the page go, and what the
conversation's next point would otherwise write again.

A claim's take finds a write's slot the same way, through the one replacement
order (`Cache::nextDiskReplacement`): a full quota gives up the copies it may
for the write, and the claim waits for the write. With no slot that way and no
transfer in flight, the KV goes as with no SSD cache (above). Before reclaim
takes a state in RAM, only a spilling request's page takes the spilled KV under
it, the state first, once nothing else is left.

### Room a freed slot returns

A freed slot returns its quota at once and its blocks to the volume
(`F_PUNCHHOLE`) once its file's IO worker finishes the transfer it is in, so the
two files together occupy about what the live slots count instead of each
keeping its high-water mark; `/status` reports that as `disk.file_bytes`, what
the slots whose blocks the files hold count, beside `disk.used_bytes`. Until the
punch the other file can take that quota, so allocated blocks can briefly exceed
the limit by the slots freed but not yet punched, bounded by the transfer each
file's worker is in: about 2% of a 10G tier in a 25-minute churn run on an M5
Max.

A write that finds the volume full anyway only reports it: its file goes on, and
the engine shrinks to the limit of the volume's reading asked after it. If the
volume still shows room above the floor, the write met a limit the measure
cannot see, such as a volume quota or a disk image whose host is full, or the
volume filled and freed again; after a second such write the tier keeps within
what it holds, with one log line, while serving continues. A volume that returns
no blocks (`F_PUNCHHOLE` fails, as on HFS+ and exFAT, which keep no holes at
all) keeps those of the slots freed, which `disk.file_bytes` goes on counting,
once with what is written there next, until a punch returns them
(`SlotFile::Backing::back`), and those of a hole before a write past the file's
end, for each slot the hole lies in (`SlotFile::Backing::stored`); the runtime
reports it once. The limit's rule counts these blocks as the tier's.

### Transfers and records

Transfers use `pread`/`pwrite` with `F_NOCACHE`, every one an aligned range.
Those of the files' IO workers, every write and a state's reads, move whole
1 MiB chunks of 16 KiB-aligned memory that start at an aligned offset of the
slot (a state's staging buffer and lane buffers) directly, everything else
through the file's own 1 MiB buffer; a KV read on the SSD readers is one read
of whole 4 KiB pages around the bytes it needs, into the readers' own memory
(`SlotFile::readAt`). A write that fails for another reason
than a full volume disables further writes to that file, with one log line.
Failed KV writes retain RAM pages; failed state writes invalidate the disk
copy. A failed read invalidates its cached data, allowing lookup to fall back
to the surviving prefix.

With `--persistent-cache`, each slot's record carries a CRC-32C of its payload,
or, in a KV file whose pages hold block records ([KV on the SSD](server.md#kv-on-the-ssd)),
one of each segment: the page's index, then each block's record. A state that
fails it on its first read is a miss. Every read of a KV copy a restart took
back checks the segments it covers: a whole or index restore that fails is a
miss, and a block or history read that fails is `kv_unreadable` for the
requests that read it. A KV record of a layout with a sliding window also
carries its copy's serial (`KvSlotLabel`), and a start takes a block back with
its base part, and with a window part of the same copy, paired by the block's
id and identity and that serial, where one landed; a state only where every
block of its tail has one. As adoption ends the slots it leaves behind go back
to the volume (`SlotFile::finishAdoption`).

### The disk tier in `/status`

`/status` reports the shared quota, its limit, the write budget and KV
transfers under `disk`. Its cumulative `read_bytes` and `written_bytes` count
bytes transferred by file IO across KV and state files, including partial or
cancelled transfers. They exclude
filesystem metadata and physical SSD write amplification. Its write rate,
`written_last_hour_bytes` and `written_last_day_bytes`, is what the write
budget counts, the host pages of each write submitted, in the last 60 and
1,440 minutes of the awake clock (`model::DiskBudget::writeRate`). State transfers appear
under `state` (`disk_bytes`, `offloads`, `disk_hits`, `disk_promotions`). Cache
counters include:

- `kv_disk_hit_tokens`: the pages completed KV transfers restored, 32 tokens
  each, whether or not a request reused every token of a page. Shared
  transfers count once, including those completed before cancellation or a
  resource retry.
- `lost_state_misses`: lookups that matched KV where a reusable state used to be,
  and starts that gave up a state whose prefix memory could not hold.
- `prompt_tokens`, `reused_tokens` and `reused_disk_tokens`: the started
  requests' prompt tokens, the tokens they resumed from, and of those the KV
  only the SSD held when the lookup chose its chain (`Cache::diskOnlyTokens`);
  `token_hit_rate` is the second over the first.
- `reuse_ends`: starts by why their reuse stopped (`ReuseEnd`), decided from the
  final lookup: no matched KV; matched KV past the state resumed from; a restore
  that failed on an earlier attempt past where the start resumed; else the
  prompt's end of the shared prefix. Whether the next block was one the quota
  gave up is not known: a block whose only copy went is erased with no trace,
  and `copiesGivenUp_` holds only blocks whose page stayed, which still match.
- `probe_hashed_blocks`: KV pages hashed to rank waiting requests between
  commands. A waiting request's match is kept across passes and extended only
  past what the cache changed.

## Native protocol

The engine receives `ignore_eos` as bit 0 of the request frame's flags word and
`return_progress` as bit 1; the word rejects undefined bits.

A request whose thinking a budget caps may carry a thinking budget: its tokens,
the end tokens the engine selects where it runs out, the last of which closes
thinking, a second token that also ends it, a call's opening where the output
may call a tool, and the opening tokens of a model that opens its reasoning
itself, as Flint and Inkling 2 do. The engine counts the thinking tokens it
selects, and then the end tokens. Where the opening tokens are not empty, a
block is open from the output's start where the prompt ends with the last of
them, as a custom template's generation prompt may open it, and otherwise opens
where the output begins with them all; the budget ends with that block. Where
the model opens its thinking again after text, as Inkling 2 does, bit 3 of the
flags word says so and the budget holds for the whole output: a block opens
wherever the request selects the opening's last token, its kind, and closes
where thinking ends, keeping the thinking tokens left for the next block. Where
the opening is a message's header, which every message of the model opens with
and which names the message's recipient in its token before the last, as Muse
Glimmer's `<|start|>assistant to=self<|message|>` does, bit 4 says so too: a
block opens only where the request's tokens, its prompt's then its output's,
come to end with the whole header, which the prompt may have begun. A
cycle's acceptance retains no row past an opening or a close, so each cycle
starts in a block or out of one: in one, the cutoff counts from its first token,
and out of one with no thinking token left, one small dispatch gives the
opening's last token -inf as its logit in each of the lane's rows before the
selection reads them, so the model opens no other block; for a header it gives
the recipient -inf only in the rows whose context, the lane's tokens and then
the draft tokens on the row's path, ends with the header's tokens before the
recipient, so the model writes its next message to another. In the selection where
the budget runs out, one small dispatch gives the rows of that depth and deeper
the end's tokens, unless a draft token on the row's path up to that depth ended
thinking, so acceptance keeps the draft only where it drafted the end. Once no
thinking token is left, the end starts at a selection's row 0, before which no
draft token can end thinking, and the end tokens left are the lane's proposals,
a chain of its tree the selector takes before any draft row (none beside it
could be accepted), so a decode cycle accepts as many of them as it verifies;
the request's speculation counts leave those proposals out. A constrained
request's end waits for its grammar: along each row's path it starts at the
first of the path's rows from the cut whose mask admits its first token, the
path's rows before it keeping their own selections, which the engine counts as
thinking past the budget, and it replaces no proposals before it has started, as
only the verify reads the masks. A selection where no budget runs out, and no
lane out of a block has spent its budget, dispatches nothing more.

Requests carry the score-token IDs and Done events the selected f32 logits; the
server and the engine must speak the same native wire version. Scoring requires
2–255 distinct, in-vocabulary tokens, no images or generation constraints, and a
zero output budget. It may use the full context window because no generated
token needs a reserved position. The final prefill chunk runs the target head
but no sampling policy or DFlash decode. Successful scoring emits no Tokens
event, finishes with Stop, and reports zero decode time. Cancelled requests
carry no logits.

A Stop frame, its payload a request's u64 id, ends a request whose output
matched a client stop condition: the engine finishes the request as Stop, a
completion, where a Cancel frame would finish it cancelled. A Stop before the
request's first token cancels it, and one for a request that has already
ended is ignored.

An engine sends Warming once it holds its weights, with the steps of its
warm-up done of all, and again as each step ends
([Warmup and pipelines](#warmup-and-pipelines)), then its Ready event when the
warm-up is done; the server prints the first engine's Warming and writes it to
its serve record, where the app shows it as the start's Warming up step and
its progress. A relaunched engine's Warming goes no further: its warm-up is
part of the recovery, which the record names as one phase from the failure
on ([serve record](server.md#serve-record)).
Ready says what the start serves: its lanes, the context it resolved (a
relaunch may serve less than the first engine did), whether it admits
images, and the target's vocabulary, stop
tokens and mask rows, from which the server sizes its token masks and against
which it checks its tokenizer; and with a persistent cache the file in its
directory where the server keeps its replies' tokens
([persistent cache](server.md#persistent-cache)). Its transport is open before it reads its
command line, so a start that fails before Ready, as when `--max-context`
exceeds what the model or its budget holds, writes its report to stderr,
sends a StartFailed event in its place and exits. A start whose server has
gone, which closes its input, stops as on a stop signal. StartFailed classes the
failure for the server's restart policy and the app's words: host memory, a
driver allocation, the memory budget or the context the plan holds (with what
the start needed against what it had, and whether this Mac, `--max-memory` or
the SSD cache's room bounded it), configuration, the model's files, the
device, a start command short of GPU memory, or internal. The server ends the
start with its message (`Error · …`, or `Engine restart failed · …` for a
relaunch). An engine that ends before either, as a crashed one does, ends it
with how it exited, which a serving engine's failure (`Engine failed · …`)
says too: `the engine crashed with SIGSEGV` (or with whichever signal other
than SIGKILL ended it), `the engine was killed by SIGKILL, likely because
memory ran out` (macOS kills a process so when memory runs out), or `the
engine exited with status N`; one whose output ends while it still runs, with
`native protocol reached EOF`.

The time limits the processes hold each other to live in
`runtime/Supervision.hpp`: Metal's 5 s event wait, the 120 s command watchdog,
the 30 s loop step (a frame waits at most one step to be read, and a status
request is answered within it), the 6 s flush of a clean stop, the 15 s from
a stop signal to the engine's exit, the 60 s probation of a start, and the
30 s a start waits for memory the host or Metal refused. The server mirrors
the ones it times the engine by (`server/protocol.py` `SUPERVISION`), the app
the stop budget, and `protocol_golden.txt` pins every copy; the server derives
each of its thresholds from them in `server/supervision.py`.

## Failures and crash traces

A row that is not finite is a per-request failure, not an engine fault. Every
prefill chunk checks the last row of each lane's final hidden, which a value
that is not finite anywhere in the chunk, or in the state it computed from,
reaches through the recurrent state, and through attention on a GPU whose tile
weighs non-finite keys and values (some families' tiles give them zero weight,
for every reader); a token selection finds one as
a logit row with no selectable token, its admitted logits all NaN or -inf
(sampling penalties leave those as they are), and a score request as a score
logit. The engine reports `model_result_invalid` for that request alone, a
selection's message counting the row's NaN, +inf and -inf logits, before it
publishes the failing step's cache state or any output, and the rest of the
batch finishes normally. Since every step that
publishes was checked, what earlier steps published stays, as it does for a
cancelled request. A damaged state is one way to such a result: a request
whose first step from the state it restored is not finite takes that state out
of the cache, and the next request with the prompt computes it again. Values
that are not finite cannot reach the next holder of a request's memory either:
a page a request takes comes with zeros in the rows its work does not write,
and the lane of a request that found one returns its draft rings cleared, since
attention weighs rows past a request's end by zero and a BF16 value is read as
stored (0 × NaN is NaN). GPU faults and broken engine invariants stay fatal and
still mark the runtime unhealthy.

Request logs omit bodies; full crash traces require explicit
`SPLASH_CRASH_TRACE=1` and can contain private conversation data. With it, the
last frames of an engine that fails after Ready, at most 512 and 16 MiB, are
written to `~/Library/Logs/Splash/crash/`, which keeps the newest four traces
within 64 MiB; a start that fails was sent nothing to replay, and writes none.
A frame over 16 MiB, such as an image's pixels at Inkling 2's largest size, is
kept only as a marker with its size and SHA-256 (`omitted_frames` counts them), and a trace
missing engine input that way cannot be replayed.
`python -m server.crash_trace <trace>`, run from the checkout root, replays a
trace.
