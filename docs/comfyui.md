# Splash's engine inside ComfyUI

Only the nodes that load are others: *Load Diffusion Model (Splash)*, *Load CLIP
(Splash)* and *Load VAE (Splash)*. Whatever a workflow does with these models in
ComfyUI it does with them too. The four models are Qwen-Image-2.1, Z-Image,
Ideogram 4.6 and MiniMax-H3 with its image model. Any other file is opened as
ComfyUI's own loader opens it.

The engine is the command `splash steps`, a process beside ComfyUI for each file
that is loaded. [Steps](steps.md) lists its messages. `dev/tests/comfyui/reference.py`
speaks them too and computes with ComfyUI's own layers, from the messages alone, so
that a test can tell what the plugin says from what the engine makes of it.

## How it stays complete

The model is ComfyUI's own, opened by its own loader. Until something moves its
weights to the GPU that takes 8 MB for Qwen and 0.1 GB for H3, as they stay in
the mapped file. Those of a text encoder and a VAE stay there too, which ComfyUI by
itself copies on a Mac: 8 GB for Z-Image's text encoder, in 0.5 to 2 s on an M6.
Only its innermost function, `_forward`, is ours: inside every
wrapper, beside every option that nodes set. For each call it goes one of three
ways.

1. **The engine** computes the step.
2. **The engine, with hand-over**: ComfyUI's own `_forward` runs, and in it a
   run of blocks is one request to the engine. Rows go over only where a patch
   looks at them.
3. **ComfyUI** computes it all, where a node changes what happens inside a block,
   and where there is no engine, or the engine says that it cannot. The text under the
   loader says why; the log and a notice in the page say also what to do about it:

       ComfyUI computes Qwen-Image-2.1 itself, more slowly: a node has it make tiling pictures. Without that node Splash computes it

A prompt's states are computed once somebody looks at them (`later.py`), with the
patches and hooks of the moment at which it was encoded. Without CFG nobody looks at
those of a negative prompt, which nodes and workflows encode all the same: 1.2 s for
Qwen-Image-2.1 on an M6, at every new prompt.

Which way is asked anew at each call, as a node may put a hook on a layer in the
middle of a run, and as ComfyUI, short of memory, does not load a model again whose
clone has other code in its layers. The look at all 920 modules of Qwen takes 0.4 ms:
for hooks, for a `forward` of a module's own, for a class whose `forward` is written
outside of ComfyUI, and for modules that were not there when the file was opened. What
it cannot see is a node that writes into the weights in place, past `add_patches`:
PyTorch counts no writes in the tensors that ComfyUI loads, and to compare them all would
take seconds. The engine then computes with the file's.

A reason that lies in the MODEL or in its file stays with it. One that lies in a run, as
a reference latent, a size or a batch, does not: the next run begins with the engine, for
the time that it takes to load.

The text under a loader comes by ComfyUI's own `send_progress_text`, which its page
shows below any node. So a loader asks for its node's id, and ComfyUI opens the file
again where another workflow has the loader under another number. The page takes such
texts away as a run ends: `web/notice.js` puts back what each loader said last, and
shows a notice where ComfyUI computes. The page shows a text only while the graph with its
node is open, so what the loaders in a subgraph said stands on the subgraph's node too.

Merging, saving, extracting a LoRA and hooks find the model that they know. A
node that leaves a MODEL to ComfyUI does so for that MODEL alone, not for others
of the same file. [The table](#every-node) says which way each node goes.

## Where things are

In `comfyui/comfyui-splash`, each file with its matter at its head:

| | |
|---|---|
| `__init__.py`, `nodes.py` | Splash's nodes, and what ComfyUI is given as it starts |
| `stock.py` | ComfyUI's own loaders with Splash behind them |
| `model.py` | a diffusion model: opening its file, and which way a call goes |
| `between.py` | the hand-over between its blocks, and the patches of nodes there |
| `patcher.py` | what ComfyUI loads of a model, and what of its changes only ComfyUI can compute |
| `link.py` | the engine of one file, whether a diffusion model's, a text encoder's or a VAE's |
| `families.py` | what ComfyUI hands to each denoiser, as rows for the engine |
| `controls.py`, `places.py` | ControlNets; the places of rows that a node has moved |
| `weights.py` | what nodes change in weights, as the engine takes it |
| `text.py`, `pixels.py` | text encoders and their vision towers; VAEs |
| `later.py` | rows that are computed once somebody looks at them |
| `gguf.py` | GGUF files for ComfyUI's own code |
| `engine.py` | finding Splash's engine, and talking with it |
| `prompt.py` | *Fuller Prompt* |
| `downloads.py`, `web/downloads.js` | what a workflow lacks |
| `words.py`, `web/notice.js`, `web/words.js` | what a user is told, and in which language |
| `web/workflows.js` | the order and the language of the ready workflows |

A further model needs its denoiser in `FAMILIES` (`families.py`) and, if it has a ControlNet, a
`Kind` in `controls.py`; its text encoder in `ENCODERS` (`text.py`); its VAE in `is_known` and
`KNOWN` (`pixels.py`); its name in `MODELS` (`prompt.py`) if `--rewrite` takes it; and for the
tests a small one in `dev/tests/comfyui/tiny.py` and its cases in `survey.py`.

## Where the time goes

Qwen-Image-2.1 Turbo in int8, 1024 x 1024, 8 steps, on a 48 GB M5 Pro, seconds:

| | ComfyUI (`--use-pytorch-cross-attention`) | Splash alone |
|---|---|---|
| start and load | 0.6 to open the files, 1.1 to the GPU; none when warm | 2.0 each time, of which the engine itself takes 0.2 to 0.4 |
| text encoder | 4.0 the prompt, 3.7 the negative one, on the CPU | 0.55 |
| (`--gpu-only`) | 1.8 and 1.6, on the GPU | |
| a step | 6.3 the first, 4.66 the others | 1.29 the first, 1.23 the others |
| VAE | 2.5 the first time, 1.5 | 0.6 |
| a new prompt, warm | 48 (sum; 48.8 measured) | 13.5 |

With Splash's denoiser in the middle, sums of these parts, not runs:

| | a new prompt | another seed |
|---|---|---|
| ComfyUI's text encoder and VAE | 19.2 | 11.6 |
| Splash's text encoder, ComfyUI's VAE | 12.7 | 11.6 |
| both Splash's | 11.8 | 10.7 |

The plugin itself takes 1.5 ms a step, and 13 ms the first time.

For an edit the text encoder looks at the picture too, by its vision tower, which the engine
computes: 0.5 to 0.6 s for one of 1024 x 1024 on that Mac, where ComfyUI's own takes 7 to 9 on
the CPU, and as long again for the negative prompt of Qwen-Image-2.1. What the tower makes
of a picture stays for the next prompts, 32 MB for this one, until ComfyUI lets go of the text
encoder or asks for memory. Each text encoder keeps 256 MB of pictures, or a single one that is
larger; of a prompt with more than fit, those that came first. A tower that a node changes is
ComfyUI's.

## Weights that nodes change

A low-rank update goes to the engine as two matrices and a strength, one LoRA
once, whatever strength it gets later. All else that lands in a ModelPatcher
(LoKr, LoHa, GLoRA, OFT, BOFT, DoRA, differences, whole weights, merges, scaled
or cut in any way) is computed by ComfyUI's own `calculate_weight`, from the
stored weight and in its format, rounded as ComfyUI rounds it.

Nothing is written to the disk: a changed copy of a whole model would be 7 GB
for Qwen and 21 GB for H3. The engine hears names, types and shapes, asks for a
block's tensors when it comes to it, and gets them through the pipe. Here a
matrix is gone once it is sent.

Measured on the GPU, computed and sent, with an engine that throws them away:

| | time | sent | most memory here |
|---|---|---|---|
| Qwen: a plain LoRA of rank 64 on all 192 matrices | 0.09 s | 0.64 GB | 1.3 GB |
| Qwen: LoKr on one matrix | 0.06 s | 0.02 GB | 1.8 GB |
| Qwen: LoKr on every matrix | 5.0 s | 7.0 GB | 2.8 GB |
| Qwen: two models merged | 9.2 s | 7.0 GB | 2.7 GB |
| H3: LoKr on every matrix, from 6 of its 52 blocks | 10 to 13 s | 21 GB | 6.3 GB |
| H3: two models merged, from the same | 20 to 26 s | 21 GB | 5.7 GB |

That is once. Then the engine has them in its memory, as many bytes as the blocks
that they replace, and another seed or prompt costs nothing. A block that it had
to give up comes again for 0.16 s (LoKr) to 0.29 s (merge) of Qwen's. Another
strength of a LoKr is another weight, and is computed anew.

Weight hooks change weights from call to call. The engine holds a set of weights
for each combination of hooks and strengths, and each conditioning says to which
it belongs. Sets that neither this run nor the last one used go.

## GGUF, fp8 and fp4

ComfyUI reads no GGUF. `gguf.py` gives it the tensors of one over the mapped file, each
weight as a tensor of ComfyUI's own kind for packed ones (`QuantizedTensor`), with a layout
that makes numbers of it once something computes with it. So the MODEL is there in 0.03 s,
knows its family, and nodes that change weights get theirs in 16 bits, as after a LoKr or a
merge; the others go to the engine as the file has them. Where ComfyUI computes it all, the
weights stay packed, LoRAs and all: a layer makes numbers of its own as it runs and adds
the patches then. A saved MODEL has 16-bit weights.
The pack [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) needs not be there. If it is, and Splash opened ComfyUI, its loaders
have Splash behind them, and what Splash does not know they load themselves
(`stock.py`): they are replaced before each prompt, as the pack may load after ours.

fp8 and fp4 (NVFP4, with AWQ's scales too) ComfyUI opens itself, and the engine reads the
same file. How it computes with either is in [packed weights](internals.md#packed-weights).
unsloth's fp8 files have the names of torchao, which ComfyUI does not know: *Load Diffusion
Model (Splash)* opens them, and ComfyUI's own loader does not.

These files have been tried, on two M6 of 12 GPU cores, with 32 and 24 GB. A denoiser's times are seconds a step at 1024 x 1024 after the first; *in 8 bits* is what
*weights* of *Splash Options* does:

| file | model | Splash | without the Neural Engine | in 8 bits | ComfyUI |
|---|---|---|---|---|---|
| int8_convrot, 6.2 GB | Z-Image Turbo | 1.65 | 1.79 | as the file is | 5.80 |
| GGUF Q8_0, 7.2 GB | Z-Image Turbo | 2.62 | 3.70 | 1.92 | 4.19 (ComfyUI-GGUF) |
| GGUF Q4_K_M, 3.9 GB | Z-Image Turbo | 2.54 | 3.53 | 1.79 | 5.00 (ComfyUI-GGUF) |
| nvfp4, 4.5 GB | Z-Image Turbo | 2.60 | not measured | 1.87 | 4.87 |
| int8_convrot, 7.3 GB | Qwen-Image-2.1 Turbo | 1.73 | not measured | as the file is | not measured |
| GGUF Q4_K_M, 4.2 GB | Qwen-Image-2.1 Turbo | 3.05 | 4.73 | 2.06 | 5.42 (ComfyUI-GGUF) |
| unsloth's FP8, 7.1 GB | Qwen-Image-2.1 Turbo | 3.22 | not measured | 2.01 | does not open it |

The int8 files attend in 8 bits too, as they ask for that; a GGUF asks for nothing and
attends in 16. So a GGUF saves disk and memory here, not time.

Of a text encoder's, the time is that of a prompt, once its file is in macOS's cache; the
states' distance is that of the mean token from what the file's weights come to in fp32:

| file | encoder | 48 tokens | 512 tokens | from fp32 |
|---|---|---|---|---|
| bf16, 8.0 GB | Qwen3 4B, Z-Image's | 0.28 s | 0.33 s | 0.5 % |
| fp8_mixed, 5.6 GB | Qwen3 4B | 0.30 s | 0.38 s | 0.5 % |
| GGUF Q4_K_M, 2.5 GB | Qwen3 4B | 0.23 s | not measured | not measured; 9 % from the bf16 file's |
| int8_convrot, 9.4 GB | Qwen3-VL 8B, Qwen-Image's and Ideogram's | 0.31 s | 0.45 s | 0.8 % |
| fp8_scaled, 10.6 GB | Qwen3-VL 8B | 0.57 s | 0.77 s | 0.7 % |
| nvfp4_awq, 15.7 GB | Qwen3-VL 32B, MiniMax-H3's | 1.50 s | 3.0 s | 0.3 % |

`minimax_h3_video_vae_fp16` decodes 22 frames of 256 x 256 in 0.95 s, and ComfyUI in 11.2;
the pictures are 0.1 % (RMS) of the brightest value apart.

**Not tried** with a published file, but with small ones of random weights: Comfy-Org's fp8 of
MiniMax-H3 and nvfp4 of MiniMax-H3-Image, and GGUF files of Ideogram, MiniMax-H3 and
MiniMax-H3-Image. A GGUF of Qwen3-VL by llama.cpp has its vision tower in another file
and is refused, so that Z-Image's is the one text encoder that a GGUF of it works for.

The pictures are ComfyUI's but for details. Over three prompts and one seed the finished
latents are so far (RMS) from those of ComfyUI, or ComfyUI-GGUF, with the same file:

| file | as in the file | in 8 bits |
|---|---|---|
| Z-Image Q8_0 | 14 to 31 % | 14 to 37 % |
| Z-Image Q4_K_M | 13 to 30 % | 12 to 32 % |
| Z-Image nvfp4 | 14 to 37 % | 16 to 33 % |
| Qwen-Image-2.1 Q4_K_M | 3 to 9 % | 2 to 11 % |

ComfyUI-GGUF's own of Z-Image's two files are 36 to 43 % from each other, and Qwen's int8 file
is 17 to 39 % from its Q4_K_M.

## Patches between the blocks

ComfyUI's `_forward` hands the rows of a block to the next. Here they are a
tensor that knows its shape alone. If the next block takes it as it is, the two
become one request; if a patch reads it, the engine computes up to there. A
patch that looks at nothing has nothing handed over.

Rows go through memory that both processes map, in 16 bits, as ComfyUI has them.
There and back on the GPU, medians:

| | rows | time |
|---|---|---|
| Qwen, 1024 x 1024 | 34 MB | 2.2 ms |
| Z-Image, 1024 x 1024 | 32 MB | 1.5 ms |
| Ideogram, 1024 x 1024 and 300 tokens | 41 MB | 1.6 ms |
| H3, 832 x 480, 5 s | 160 MB | 5.0 ms |

With the published Qwen file and an engine that answers at once, a step takes 16 ms
with patches that look at nothing, which is ComfyUI's layers around the blocks, and 56 ms
with one after every second block.

## ControlNets

A Fun ControlNet for these models, as [alibaba-pai](https://huggingface.co/alibaba-pai) publishes them, is blocks of the model's own kind in a file of their
own, and the node puts it between the model's blocks as patches. The plugin knows these
patches (`controls.py`) and hands none of them over: a step with ControlNets is a whole
step of the engine, which runs the nets' blocks among the model's. The engine hears once
which file it is, its strength, which of the model's blocks its own follow, and the latent
that it goes by, as the node has made it of its pictures and masks. So strength, start and
end, masks, several at once, CFG, LoRAs, weight hooks and batches work as they do in
ComfyUI, and outside its steps a net costs nothing.

A MODEL_PATCH does not say which file it is of. So the plugin has ComfyUI's node *Load Model
Patch* note it: one net may be there in two formats, and two nets may share weights. One that
another node has loaded, or whose weights a node changes, ComfyUI computes. The weights of
those that the engine computes ComfyUI does not load beside the model, and the copy of 16-bit
ones that its loader has made in memory gives way to the mapped file. The control image is
encoded once for all seeds: ComfyUI's patches forget it at the end of each run, and here they
keep it.

A step in ComfyUI at 1024 x 1024 with the published files, and ComfyUI's own with the
ControlNet. The M6 did nothing else; on the M5 Pro other work ran:

| | Mac | without | with the ControlNet | ComfyUI alone |
|---|---|---|---|---|
| Qwen-Image-2.1 Turbo, 16 blocks more, int8 | 24 GB M6 | 1.84 to 1.98 s | 2.94 to 3.14 s | 9.3 to 10.2 s |
| | 48 GB M5 Pro | 1.58 s | 2.34 to 2.52 s | 7.6 s |
| Z-Image Turbo, lite, 5 blocks more, 16 bits | 24 GB M6 | 1.67 to 1.69 s | 2.28 to 2.30 s | 6.5 to 6.6 s |
| | 48 GB M5 Pro | 1.29 s | 1.68 to 1.71 s | 4.6 s |

MiniMax-H3's, 10 blocks more in int8, has been run once, on the M5 Pro: a video of 39 frames
at 832 x 480 by the edges of another took 6.6 s a step, and 5.3 s without the net. It follows the
other's gait. ComfyUI alone has not been timed with it.

A net attends in 16 bits, as no ControlNet's file asks for 8. *Splash Options* can have it and
the model attend in 8. [Internals](internals.md#controlnets) has the times of the engine by
itself, block by block.

The pictures are ComfyUI's but for details, more or fewer by the seed. With the edges of a
picture and two seeds Qwen's finished latents are 4 and 24 % (RMS) from those of ComfyUI alone
on the M6, and Z-Image's 14 and 6 %, where another seed's are 73 to 75 %. Without a net they
are no nearer: 24 and 4 % for Qwen, and for Z-Image 17 to 37 % over six seeds, half of them
within 23 %. So far apart are Z-Image's latents by the engine with the Neural Engine and
without it too, as eight steps make much of any rounding.

A net goes by hand-over, its blocks computed by ComfyUI, where another pack's patch sits
between the blocks too, and where the engine refuses its file: the 2.0
version of Z-Image's, whose refiners add nothing, which ComfyUI sees in their values as it
loads it: its names and shapes are those of 2.1. The log says so in each run, and the page
once for each reason. A file that was refused is not tried again; after an error over a size or
memory the next run tries the net anew. Where ComfyUI computes a net after all, also in the
middle of a run, it loads the weights first that it had left to the engine.

A LoRA by ComfyUI's bypass nodes, which computes beside a layer and leaves its weight, goes
to the engine as a plain one, which the engine computes beside the layer too. The layers
around the blocks keep ComfyUI's hooks, as ComfyUI runs them in a hand-over. LoRAs of other
kinds, as DoRA, which comes to something else that way, and LoKr, stay with ComfyUI.

Where a node gives a block other rotations than its rows have, or gives them to all blocks,
the plugin looks for the places that they stand for (`places.py`) and has the engine hold the
same rows at these. So positions that are moved, stretched or scaled along an axis work, for
one block or for all, and what is no place, such as other frequencies, does not.

## What stays with ComfyUI

- *attn1_patch* and *another attention*: arbitrary code on queries and keys.
- *SeamlessTiling*. Each window of about 16 x 16 query rows sees the picture's keys wrapped
  around it, at places that differ from window to window, and the windows move with each
  block. So no places of the rows and no table for a block come to the same; frequencies
  rounded to whole turns of the picture would wrap too, but are another model's.
- *Z-Image with reference images* (`TextEncodeZImageOmni`). ComfyUI has code for a model with
  layers for the features of SigLIP, a refiner for these rows, and several texts between the
  pictures. Tongyi has published Z-Image and Z-Image Turbo, neither of which has such layers,
  and no Omni or Edit model by December 2026. Of two by others, one that comes with a SigLIP
  is not open to all, and the open one has no such layers either. The
  engine would have to run Z-Image's rows at two noise levels, which its blocks can, and to
  refine several texts and the given pictures.
- Training, and what nodes compute with a GGUF's weights where ComfyUI does it all: those
  of eleven rarer types (the IQ ones, MXFP4 and Q2_0) it cannot make numbers of, which the engine can.

## What goes to the engine

[Steps](steps.md) has the messages. The engine knows nothing of latents,
references, keyframes or sizes: it gets **rows**, as the checkpoint's own input
layers take them, what each stretch of them is, and the place of each row; it gives
back the output's rows as the output layer makes them, x0 - noise. So odd sizes, moved
positions (ScaleROPE), references of any size and number, windows, any sampler and
schedule, and inpainting need nothing in it that one picture of a prompt does not.
H3's masks are a noise level for each row.

Text, places and values are fp32. Pipes there and back take 0.3 ms for 1 MB and
13 ms for 30 MB; shared memory 0.1 and 5.5. So only the rows between blocks go
through shared memory, which is unlinked as soon as both have it mapped: nothing
is left after a crash.

- **CFG, regions, batches, windows.** Each picture of each call is a request of its
  own, about a conditioning that the engine holds by name. A second one does not
  push out the first. For Qwen's prompt that is 34 MB in int8 for 100 tokens,
  1.1 GB with a reference of 1024 x 1024, twice that in bf16.
- **Cancel** comes between two blocks, 40 ms apart for Qwen at 1024 x 1024.
- **A crash.** Nothing depends on what the engine held, so another one is started
  and the request repeated, once. Then ComfyUI goes on for the rest of the run, as after any
  error of the engine, and the next run begins with the engine again.
- **Memory.** ComfyUI's calls for memory reach `shrink`; *Unload models* ends the
  engine. It gives blocks back by what macOS says is free (`BlockStack`), which counts
  what PyTorch has too, and refuses no size.
- **The Neural Engine** keeps its share, search and record.

## Where its pictures differ from ComfyUI's

The engine rounds in other places than PyTorch does, so that a latent of the same seed
is a few percent away and its picture the same but for details. Beyond that it computes
what the model means where ComfyUI does not:

- ComfyUI's default attention on a Mac masks the text of Qwen-Image-2.1 otherwise than
  the model does. With `--use-pytorch-cross-attention` it does as the model does, and so
  does the engine always. Its pictures therefore differ from ComfyUI's default ones.
- ComfyUI's key cache for Qwen-Image-2.1 (*QwenImage21Cache*) alone moves a step by
  2.6 % (RMS). The engine keeps the prompt's keys too, those of its own first step.
- Qwen's release rounds a noise level to 16 bits, and the engine always does. ComfyUI does so
  where it computes in 16 bits, as on a Mac's GPU, but not in fp32: there 0.75 is 0.754 to
  the engine, and the latent of a tiny random model 4 % away.
- The engine leaves weights in fp8, NVFP4 or int8 as they are and adds a plain LoRA beside them.
  ComfyUI rounds the sum of both to the file's format again, with random numbers: with two LoRAs
  on a tiny random model in NVFP4 its latent is 8.5 % from the exact sum, and the engine's 0.2 %;
  in fp8 1.9 % and 0.2 %.
- Where a file has scales for the inputs of its weights (AWQ, `pre_quant_scale`), ComfyUI
  multiplies the inputs of a LoRA by them too, though it was made for the weight without them.
  The engine gives a LoRA the inputs as they are: 0.1 % from the exact sum for the same tiny
  model with such scales, and ComfyUI 43 %. No published denoiser that we know has them.
- The vision tower rounds a picture to 8 bits a color and its own rows to 16 bits. That moves the
  states of the prompt's words by 0.6 % (RMS) for Qwen's text encoder and by 0.05 % for
  MiniMax-H3's, from those with ComfyUI's tower in fp32. The rows of the picture itself are 7 and
  5 % off, and with ComfyUI's tower in bf16, on the GPU, Qwen's are 19 %.
- A seed gives another video of MiniMax-H3 than by `splash generate`, which draws the noise that is
  added between the steps on the CPU: ComfyUI's `lcm` sampler does so on the GPU. The first noise is
  the same.
- MiniMax-H3-Image is about 25 dB from `splash generate`: ComfyUI's sampler rounds the last digit
  otherwise, which the 8-bit model turns into another draw of its rounding error. With the
  engine's own rounding, through the same pipe, the picture is the same to the pixel.

## Finding the engine

`SPLASH_ENGINE` if it is set, and then nothing else; then the App in
`~/Applications` and `/Applications` (`Contents/Resources/splash/engine/splash`);
then `splash` in the PATH. The first whose `ready` has the plugin's protocol
number is taken. Else the log lists each with its reason, and ComfyUI computes.

The loaders list ComfyUI's own folders, and hand the engine the file's path:
nothing is copied, linked or installed, and Splash's own models folder plays no
part unless `splash comfyui` names it. An engine is a process of its own for each
loaded file. It starts with the first run and ends with the model, or with ComfyUI.

## Opened by Splash

[`splash comfyui`](generate.md#comfyui) names its own engine in `SPLASH_ENGINE`, and sets two more
variables. `SPLASH_PLUGIN` is the folder of the copy that gives the nodes, where a user has
another in `custom_nodes`. With `SPLASH_STOCK_LOADERS=1` `stock.py` puts Splash behind ComfyUI's
own *Load Diffusion Model*, *Load CLIP* and *Load VAE*: each loads as it always does, and what it
made goes to Splash if Splash knows the model and no option of the loader is set. Else the text
under the node says which of the two it was. Of a set option a notice says that it makes the model
slower, and what Splash takes in its place. That holds for the nodes alone: other code that uses
their classes, or calls the nodes itself, gets ComfyUI's. A loader that another pack has put in
the place of ComfyUI's keeps its own options if it is built on that one, and is left as it is if
not, as the log then says.

### What a workflow lacks

Only there does the plugin offer to download, by `downloads.py` and `web/downloads.js`. As a
workflow opens, the page sends the names that its loaders have and which of them no list has.
Nodes that are muted or passed by do not count, nor does a name that a link replaces, as one from
outside a subgraph does. `install/comfyui_models.py wanting` says what of that Splash knows and
how much it takes, and asks no Hub for it. The file of a denoiser says which model it is, as
`ae.safetensors` and the like lie in many repositories; the model's other files may be of either
weights, int8 or 16 bits. What Splash does not have the question names too: of ComfyUI's own
workflows with these models most take a file of another kind, such as MiniMax-H3's text encoder in
nvfp4. Where the loader's own list has the same model in other weights, by its name, the question
and the menu's answer name that file and the loader, and where there is such a file for each that
is missing the page says so in place of the question, as with ComfyUI's own first workflow,
Z-Image in 16 bits, where the int8 file is here. The page changes no name in a workflow by itself.
If the user says yes, `install/comfyui_models.py fetch` runs beside ComfyUI, for one model after
another:

- the whole model, as `splash generate` installs it, so that the command, the app and ComfyUI
  share it; or, where the workflow has another file in the place of one of the model's, or its
  user has it elsewhere, the files it lacks alone, into the Hub cache;
- the folders then go into ComfyUI's lists while it runs, and the page reads these anew.

The page shows how far it is, for whoever looks at it, and again after it is opened anew: the
state is the plugin's. Why a download failed it says by the kinds of `failure_kind` in
`install/hub.py`; the installer's own words are in ComfyUI's log. ComfyUI gets no token of the
app's, as the code of all its nodes could read it; the installer takes the one of `hf auth login`.
A model that the app has downloaded meanwhile is only listed.

## In other languages

ComfyUI's page takes the names of the nodes and their inputs from
`locales/LANGUAGE/nodeDefs.json`, and `web/words.js` puts what `words.py` says into the
page's language by `splashWords` in `main.json` beside it: the English as patterns, and
what stands for each. Chinese has both. `web/workflows.js` does the same to the note and the
titles in Splash's own workflows as they open, a line at a time, by `splashNotes`, which has these
lines alone: what a user has written into a copy stays as it is. The English in the code and in
the files is the source, what has no pattern stays English, and so does the log.

## Every node

By `dev/tests/comfyui/survey.py`, with ComfyUI's own nodes for these models and what packs of
others do. "The engine" means that Splash computes it. The table was made with the reference
engine, and Splash's own goes the same way in every line ([Tested](#tested)).

| node or use | models | way |
|---|---|---|
| a prompt | Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3, MiniMax-H3-Image, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF | the engine |
| CFG, prompts of one length and of two | Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3 | the engine |
| no text at all for the negative | Ideogram 4.6 | the engine |
| ConditioningZeroOut, CFGOverride, FluxGuidance | Z-Image, Ideogram 4.6, MiniMax-H3-Image | the engine |
| KSampler | Qwen-Image-2.1, Z-Image | the engine |
| KSamplerSelect heun, BasicScheduler simple | Qwen-Image-2.1, Z-Image | the engine |
| KSamplerSelect dpmpp_2m_sde, BasicScheduler beta | Qwen-Image-2.1, Z-Image | the engine |
| KSamplerSelect lcm, BasicScheduler sgm_uniform | Qwen-Image-2.1, Z-Image | the engine |
| KSamplerSelect res_multistep, BasicScheduler karras | Qwen-Image-2.1, Z-Image | the engine |
| BasicScheduler, 2 steps and 5 | MiniMax-H3, MiniMax-H3-Image | the engine |
| an odd size and a batch of 2 | Qwen-Image-2.1, Z-Image, Ideogram 4.6 | the engine |
| an image to start from (denoise 0.6) | Qwen-Image-2.1, Z-Image | the engine |
| SetLatentNoiseMask (inpainting) | Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3, MiniMax-H3-Image | the engine |
| DifferentialDiffusion | Qwen-Image-2.1 | the engine |
| ConditioningSetArea, SetMask, SetTimestepRange, Combine | Qwen-Image-2.1, Z-Image | the engine |
| two reference images (reference_latents, image_slots) | Qwen-Image-2.1 | the engine |
| two reference images (ReferenceLatent) | Ideogram 4.6 | the engine |
| reference images (Z-Image Omni) | Z-Image | ComfyUI: the workflow gives the model `ref_latents` |
| a reference image, tokens that show it | MiniMax-H3-Image | the engine |
| keyframes, a clip and a sound to go by (AddGuide) | MiniMax-H3 | the engine |
| references: an image, a video with its sound, a sound | MiniMax-H3 | the engine |
| ContextWindowsManual | MiniMax-H3 | the engine |
| MiniMaxH3SigmaShift | MiniMax-H3 | the engine |
| ModelSamplingFlux, ModelSamplingAuraFlow | Qwen-Image-2.1, Z-Image | the engine |
| RescaleCFG, APG, CFGZeroStar, CFGNorm, TCFG, Mahiro, FreSca, EpsilonScaling | Qwen-Image-2.1 | the engine |
| PerpNegGuider | Qwen-Image-2.1 | the engine |
| DualModelGuider, two MODELs of one file | Qwen-Image-2.1, MiniMax-H3 | the engine |
| EasyCache | Qwen-Image-2.1, Z-Image | the engine |
| LazyCache | Qwen-Image-2.1, Z-Image | the engine |
| SkipLayerGuidanceDiT | Qwen-Image-2.1, MiniMax-H3 | the engine, with hand-over |
| SkipLayerGuidanceDiTSimple | Qwen-Image-2.1 | the engine, with hand-over |
| PerturbedAttentionGuidance (of UNets; nothing happens) | Qwen-Image-2.1, Z-Image | the engine |
| NAGuidance (nothing happens here) | Qwen-Image-2.1 | the engine |
| UNetSelfAttentionMultiply, FreeU_V2, PatchModelAddDownscale (of UNets) | Qwen-Image-2.1 | fails in ComfyUI too |
| HyperTile | Qwen-Image-2.1 | fails in ComfyUI too |
| TomePatchModel | Qwen-Image-2.1 | fails in ComfyUI too |
| LoRA (LoraLoaderModelOnly, two in a row) | Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF | the engine |
| LoRA (LoraLoaderModelOnly, two in a row) | MiniMax-H3-Image | the engine, with weights that ComfyUI computes |
| LoKr | Qwen-Image-2.1, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF, Z-Image, MiniMax-H3 | the engine, with weights that ComfyUI computes |
| LoHa | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| GLoRA | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| OFT | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| BOFT | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| DoRA | Qwen-Image-2.1, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF | the engine, with weights that ComfyUI computes |
| a LoRA with differences of norms and biases | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| a LoRA with whole new weights (set_weight) | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| LoKr beside a plain LoRA | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| a LoRA that gives the model output heads for 3 steps | MiniMax-H3 | the engine, with weights that ComfyUI computes |
| LoraLoaderBypassModelOnly, beside a plain LoRA | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine |
| LoraLoaderBypassModelOnly beside a pack's patch between the blocks | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine, with hand-over |
| LoraLoaderBypassModelOnly with DoRA | Qwen-Image-2.1 | ComfyUI: a node puts code of its own into its layers |
| ModelMergeSimple | Qwen-Image-2.1, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF, MiniMax-H3 | the engine, with weights that ComfyUI computes |
| ModelMergeSubtract, ModelMergeAdd | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| CreateHookLoraModelOnly with keyframes (weight hooks) | Qwen-Image-2.1, MiniMax-H3 | the engine |
| LoadLoraModel (a stack) | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine |
| ModelSave of a merged MODEL | Qwen-Image-2.1, Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF | ComfyUI: it takes the weights themselves |
| ModelMergeSubtract, LoraSave (a LoRA extracted) | Qwen-Image-2.1 | ComfyUI: it takes the weights themselves |
| TrainLoraNode, SaveLoRA | Qwen-Image-2.1, MiniMax-H3-Image | fails in ComfyUI too |
| ScaleROPE | Qwen-Image-2.1, Z-Image | the engine |
| SeamlessTiling | Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3, MiniMax-H3-Image, Qwen-Image-2.1 GGUF | ComfyUI: a node has it make tiling pictures |
| SeamlessTiling with a LoRA and LoKr | Qwen-Image-2.1 int8, Qwen-Image-2.1 fp8, Qwen-Image-2.1 fp4, Qwen-Image-2.1 GGUF | ComfyUI: a node has it make tiling pictures |
| ModelAttentionBackend | Qwen-Image-2.1, MiniMax-H3 | the engine |
| BlockSparseAttention | Qwen-Image-2.1 | the engine |
| BlockSparseAttention | MiniMax-H3 | the engine, with hand-over |
| ModelComputeDtype | Qwen-Image-2.1 | the engine |
| QwenImage21Cache | Qwen-Image-2.1 | the engine |
| TorchCompileModel | Qwen-Image-2.1 | the engine |
| Fun ControlNet | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine |
| Fun ControlNet with a mask, for some of the steps, with CFG and a LoRA | Qwen-Image-2.1, Z-Image | the engine |
| Fun ControlNet with a LoRA of norms and an input layer | Qwen-Image-2.1 | the engine, with weights that ComfyUI computes |
| two Fun ControlNets | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine |
| Fun ControlNet with a mask, a sound and a picture to go by, and a LoRA | MiniMax-H3 | the engine |
| Fun ControlNet, an odd size and a batch of 2 | Qwen-Image-2.1, Z-Image | the engine |
| Fun ControlNet with reference images | Qwen-Image-2.1 | the engine |
| Fun ControlNet with weight hooks (CreateHookLoraModelOnly) | Qwen-Image-2.1 | the engine |
| Fun ControlNet whose refiners add nothing (version 2.0) | Z-Image | the engine, with hand-over |
| Fun ControlNet beside a pack's patch between the blocks | Qwen-Image-2.1, Z-Image, MiniMax-H3 | the engine, with hand-over |
| a pack's patch that replaces a block and scales what it makes | Qwen-Image-2.1, MiniMax-H3 | the engine, with hand-over |
| a pack's patch that gives a block other places | Qwen-Image-2.1, MiniMax-H3 | the engine, with hand-over |
| a pack's patch that gives all blocks other places | Qwen-Image-2.1 | the engine, with hand-over |
| a pack's patch that gives each block places of its own, and looks at the rows | Qwen-Image-2.1 | the engine, with hand-over |
| a pack's patch that turns the rows of a block as no places do | Qwen-Image-2.1 | ComfyUI: a node changes the `pe` of its blocks |
| a pack's patch that turns the rows of a block as no places do | MiniMax-H3 | ComfyUI: a node changes the `rope_freqs` of its blocks |
| a pack's patch that looks at every block | Qwen-Image-2.1, Z-Image | the engine, with hand-over |
| a pack's patch that changes the rows before the blocks | Qwen-Image-2.1 | the engine, with hand-over |
| a pack's patch that changes queries and keys | Qwen-Image-2.1 | ComfyUI: a node changes the queries, keys and values of its attention |
| a pack's patch that replaces the attention | Qwen-Image-2.1, Z-Image | ComfyUI: a node replaces its attention |
| a pack's patch that hooks a layer | Qwen-Image-2.1, Z-Image, MiniMax-H3 | ComfyUI: a node puts code of its own into its layers |
| a pack's patch that hooks a layer as a run begins | Qwen-Image-2.1 | ComfyUI: a node puts code of its own into its layers |
| a pack's patch that hooks a layer in the middle of a run | Qwen-Image-2.1 | ComfyUI: a node puts code of its own into its layers |
| a pack's patch that computes with code of its own in a block's place | Qwen-Image-2.1 | ComfyUI: a node puts code of its own into its layers |
| a pack's patch that computes with code of its own in all blocks | Qwen-Image-2.1 | ComfyUI: a node puts code of its own into its layers |
| CLIPTextEncode | Qwen3 4B, Qwen3-VL 8B (published) | the engine |
| CLIPSetLastLayer | Qwen3 4B | the engine |
| LoraLoader, for the text encoder | Qwen3 4B | the engine |
| LoraLoaderBypass, for the text encoder | Qwen3 4B | the engine |
| CLIPAttentionMultiply | Qwen3 4B | the engine, with weights that ComfyUI computes |
| CLIPMergeSimple | Qwen3 4B | the engine, with weights that ComfyUI computes |
| TextGenerateV2 (a prompt writer) | Qwen3 4B | ComfyUI: it writes text |
| SetClipHooks with keyframes | Qwen3 4B | the engine |
| TextEncodeQwenImage21 with a reference image | Qwen3-VL 8B (published) | the engine |
| VAEEncode, VAEDecode | Qwen-Image-2.1's VAE (published) | the engine |

Three of these need a word. `BlockSparseAttention` has no kernels for a Mac in
ComfyUI 0.49.0 and attends densely there; Splash's own sparse attention, for videos of
MiniMax-H3, is a switch of *Splash Options*. `ModelComputeDtype` and `ModelAttentionBackend`
choose how ComfyUI rounds, and *Splash Options* chooses how Splash does.
And three conditionings at once on Qwen end in an error of ComfyUI's own key
cache; through the plugin they work.

## The options of splash generate

Each is there in ComfyUI too, by a node of its own or by one of Splash's:

| `splash generate` | in ComfyUI |
|---|---|
| `--model` | the file in *Load Diffusion Model*, with those of *Load CLIP* and *Load VAE*; the 16-bit files alike |
| `--size`, `--seconds` | `width`, `height` and `length` of *Empty Latent Image*, *MiniMax H3 Image to Video* and its like; a length is in frames, 124 for 5 seconds |
| `--steps` | another of Splash's workflows; in one of your own the levels of *ManualSigmas* and the LoRA that goes with them |
| `--seed` | *RandomNoise*. ComfyUI draws the noise, so that a seed makes another picture than by `splash generate` |
| `--first-frame`, `--last-frame` | *MiniMax H3 Image to Video*, as in the workflow *from First and Last Frame* |
| `--keyframe` | *Add Guide for MiniMax H3*, at any frame |
| `--reference` | *MiniMax H3 Reference to Video*, *MiniMax H3 Image Conditioning*, *Text Encode Qwen Image 2.1* or *Set Reference Multi Latent*, as in the workflows that edit |
| `--no-snapback` | ComfyUI has the step as a node, *Ideogram 4.6 Snapback*, which is in the workflow that edits: leave it out |
| `--fast-decoder` | another file in *Load VAE*, as in the workflow *MiniMax-H3-Video-Fast* |
| `--sparse-attention`, `--attention-activations`, `--disable-ane` | *Splash Options* |
| `--adapter` | *Load LoRA*, as many as there are, with a strength each |
| `--rewrite`, `--port` | *Fuller Prompt (Splash)* |
| `--preview` | ComfyUI's previews: `splash comfyui -- --preview-method auto`, or in its settings |
| `--output`, `--json` | *Save Image* and *Save Video*, and ComfyUI's own API |

A changed switch of *Splash Options* has the engine load the file anew in the same
process, and ComfyUI open nothing. *Fuller Prompt* runs `splash generate --rewrite`
of the Splash whose engine computes, so that the texts are the same; it never
downloads a model.

## After a release of ComfyUI

The plugin stands on parts of ComfyUI that a release may change. What becomes of it then:

- **It fails as ComfyUI starts**, with the name in the log: a module, class or function that a
  file imports at its head.
- **It is slower**: what is known by its name alone. If the functions
  `ModelPatcher.set_model_optimized_attention` and `make_attention_override` (`between.py`), the
  injections `bypass_lora` or the variable `self` in them (`patcher.py`) get another name, ComfyUI
  computes the model, and the text under the loader says that a node changes it. If the classes of
  the ControlNets' patches do (`controls.py`), their blocks are ComfyUI's again.
- **Nobody is told**: if the variable `previous` in `make_attention_override` gets another name,
  the attention that another pack has put there is passed over. If the line `loaded partially`
  does, it is in the log again, which harms nothing.

What a release adds: a condition that the engine is not told of (`takes` in `families.py`) has
ComfyUI compute the step. Options and places for patches that are new are named by a test,
`test_what_a_later_comfyui_adds_is_not_passed_over` in `in_comfyui.py`. So run
`make test-comfyui-real` in the new ComfyUI: it finds all of these but the last kind.

## Tested

`dev/tests/comfyui/survey.py` runs each line of the table twice, by ComfyUI's loader and by
this plugin's, on small models with random weights, and compares the latents. Then it runs
it by the plugin's once more with another seed, which has to go the same way. It
fails where they differ by more than 0.2 % of the largest value. Most are the same
to the bit; the largest differences are 1.3e-3, of a GGUF that is merged and saved, and 8e-4,
where a node chooses another attention for ComfyUI. The reference engine knows of a model what the messages say and
nothing else, so what is the same here an engine can compute from them.

With Splash's own engine in the reference's place (`LISTENING_TO`), on a 32 GB M6, every
line goes the way that the table says. ComfyUI computes in fp32 there and the engine in
16 bits and int8, and the largest differences are 0.3 % of the largest value for Qwen,
0.8 % for its int8 file, 1.0 % for Z-Image, 0.7 % for Ideogram and the text encoder, 1.3
% for MiniMax-H3 and 0.9 % for its image model. With the published files, on a 24 GB M6:
1.5 % for Qwen's text encoder (on an M5 Pro 0.8 %, and 1.7 % with a picture), and for
its VAE 2.7 % at the worst and 0.4 % RMS after an encode, a decode and an encode of
noise; ComfyUI's own on that GPU is 6.7 % and 1.7 % from itself in fp32.

With the published files on the GPU:

- Qwen in int8, one step at 1024 x 1024: the same to the bit as ComfyUI without
  its key cache, by the engine's way and by the hand-over. ComfyUI with the cache
  is 2.6 % (RMS) from ComfyUI without it.
- A workflow of Qwen-Image-2.1 with all three loaders replaced and no engine to be
  found: the same picture as ComfyUI's, pixel for pixel.
- The text encoder Qwen3-VL 8B and Qwen's VAE, on the CPU: the same to the bit. With a
  picture, which the tower gets in 8 bits a color, 0.01 % of the largest value.

`dev/tests/comfyui/in_comfyui.py` tests what a workflow does not show: what is loaded, held and
sent again for another seed, size, prompt or strength; that nothing is left on the
disk; stopping within a step (0.2 to 0.4 s with blocks of 94 ms) and the bar's
progress; an engine that ends in a step or between patches; one of another
version, one that refuses, none; memory given back; and that no engine is left
behind. `dev/tests/comfyui/downloads.py` downloads what a workflow lacks, while ComfyUI
runs, from a server of its own in the place of Hugging Face.

What the plugin does and says in ComfyUI's page is tested without a ComfyUI, by `make check`:
`dev/tests/install/test_comfyui_page.py` runs `web/*.js` in Node.js and holds the Chinese to the
sentences in the code, and `test_comfyui_workflows.py` beside it looks at the ready workflows.

MiniMax-H3's published ControlNet 2.0 in int8 has been run, beside a published LoRA, and
neither compared with what ComfyUI alone makes of it. Not tested, as nothing here could: its
ControlNet 1.0 and Ideogram's published files.

These run in a ComfyUI that is installed, with a reference in place of the engine or, by
`LISTENING_TO=ENGINE`, with the engine itself:

```sh
make test-comfyui-real COMFYUI=FOLDER                             # in_comfyui.py, downloads.py and survey.py
FOLDER/.venv/bin/python dev/tests/comfyui/survey.py FOLDER --table      # the table above
FOLDER/.venv/bin/python dev/tests/comfyui/in_comfyui.py FOLDER          # what is kept, stopping, crashes
FOLDER/.venv/bin/python dev/tests/comfyui/workflows.py FOLDER           # the ready workflows
FOLDER/.venv/bin/python dev/tools/comfyui_workflows.py FOLDER           # writes them
```
