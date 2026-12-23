# Steps for another program

`splash steps` computes a denoiser's steps, a text encoder's states and an
autoencoder's pixels for a program that has a workflow of its own, as ComfyUI
does. That program keeps the sampler, the schedule, guidance, masks, tokens,
sizes and files; Splash gets rows and gives rows. One command serves one file at a
time, and runs until its input ends. `runtime/diffusion/Steps.mm` is the command,
`StepsDenoiser.mm` what it does with a denoiser, and `StepsPipe.mm` its end of the
pipe.

It is the native binary's command (`build/splash steps`; in the app
`Contents/Resources/splash/engine/splash steps`) and takes no arguments.

## Messages

The program writes to the command's standard input and reads its standard output.
A message is a line of JSON, and after it as many bytes as its `bytes` says, if it
has that. What the program asks is in `do`, and what the command tells in `event`.
The first event is

```
{"event":"ready","protocol":1,"version":".."}
```

A program that knows another `protocol` ends here. Each message then gets one last
event: the one named below, `{"event":"error","message":".."}`, after which the
command is as it was before, or `stopped`. Before it may come

- `{"event":"progress","done":n,"total":n}`: how many blocks have run;
- `{"event":"want","id":n,"names":["..",..]}`: the command needs tensors that the
  program has (below), and goes on once it gets `{"do":"take","bytes":n}` with
  their bytes, one after the other in that order.

`{"do":"cancel"}` may come at any time, and has no answer of its own: what the
command does ends between two blocks with `{"event":"stopped"}`, a `want` with it,
and where it does nothing the message is passed over. Numbers that name things are
the program's to choose, from 0 to 4294967295, but that a set of weights, a
sequence and a ControlNet have different ones. A `load`, a sequence, a ControlNet or
shared memory in place of an earlier one has that one go first, also where an `error`
follows, and a ControlNet takes the sequences held with it along. A set takes the place
of the earlier one of its number, and has the sequences held for that go, once it is
there: after an `error` they stay. Values are fp32, little-endian, but for tensors,
which have their own type.

Status 0 follows the end of the input. A message that breaks these rules, such as a
line that is no JSON object, ends the command with a word on standard error.

## A file and its weights

```
{"do":"load","kind":"denoiser","model":"/path.safetensors","attention_activations":null,
 "packed_weights":null,"ane":true}
{"do":"load","kind":"text","model":"/path.safetensors"}
{"do":"load","kind":"pixels","model":"/path.safetensors"}      -> {"event":"loaded"}
```

A file is safetensors or GGUF, which an autoencoder's is not, nor a text encoder's whose
vision tower is in a file of its own.
`attention_activations` is `"int8"`, `"bf16"` or, as the file asks, null; `ane`:
whether the Neural Engine may take a share. `packed_weights` is for the weights of a
GGUF and for fp8 and fp4 ones ([packed weights](internals.md#packed-weights)):
`"int8"` has them multiplied in 8 bits, which rounds them once more, and null or `"bf16"`
in 16. Where `loaded` has `"packed":true`, `"int8"` would be faster. A denoiser may also be told
`"sparse_attention":true`: the videos of MiniMax-H3 then attend sparsely
([sparse attention](generate.md#sparse-attention)), as `--sparse-attention` has them,
at all steps of the `schedule` but its first fifth. `loaded` has `updates`, the modules that
take LoRAs, unless all do. The files are those that ComfyUI has, and stay where they
are. Once one is written over, what follows ends in an `error` until it is loaded anew.

```
{"do":"weights","set":1,
 "updates":[{"id":4,"strength":0.8,"tensors":{"to_q.lora_A.weight":["BF16",[32,4096]],..}}],
 "replaced":[{"id":5,"tensors":{"to_k.weight":["I8",[4096,4096]],"to_k.weight_scale":["F32",[4096,1]]}}]}
                                                                -> {"event":"weights"}
```

A set of weights is the file's with these changes; one without any comes first.
`updates` are LoRAs, their names those of the file's modules or of the parts that
diffusers has for them. `replaced` are whole tensors in place of the file's, in any
type that the file could have, for what is no LoRA (LoKr, DoRA, merged models). The
command asks for a tensor when it comes to it, a changed block's as the block is to
run, keeps blocks that it cannot read from the drive while there is room for them, and
asks again for what it has let go. Several sets may be there at once.

## A denoiser

What a request is for the model is one sequence of rows, and does not change from
step to step but for the output's values:

```
{"do":"hold","name":2,"set":1,"text":[33,4096],"given":[[1024,64]],
 "stretches":[{"of":"text","rows":7,"most":0},{"of":"given","rows":1024,"most":0},
              {"of":"text","rows":26,"most":0},{"of":"output","rows":4096}],"bytes":n}
                                                                -> {"event":"held"}
```

A stretch is rows that follow one another and start from one layer of the file:
`text`, the text encoder's states; `given`, latents that are there already; the
`output`; or `pad`, copies of the file's tensor `name`. `kind` is 0 for pictures and
videos, 1 for text and 2 for sound, where a model tells them apart, and `most` bounds
the noise level of the rows, 1 where it is not said. After the line come the text's
rows, those of each `given`, and three places for each row of the sequence, along
time, height and width. All values are as the file's own input layers take them. So
sizes, references, windows and moved positions need nothing more. Where the output
ends with a video, `"video":[frames,rows,columns]` may say so, for sparse attention.

```
{"do":"step","held":2,"sigma":0.8,"schedule":[1.0,0.8,0.45,0.0],"bytes":n}
                                                                -> {"event":"velocity","bytes":n}
```

After the line come the output's rows at the level `sigma`, from 0 to 1, and the
answer has as many values: x0 - noise, for each of them. `schedule` is a hint, for
which levels to get ready at once; any other level may come. MiniMax-H3's steps have
more: `sound_sigma`, the level of the sound, whose rows come before the video's;
`heads` and `sound_heads`, the weights of the output heads; and `levels`, where a
mask keeps some of what is there: how many noise levels follow the rows, one for each
of them.

A sequence may go by ControlNets, those of the Fun kind that there are for Qwen-Image-2.1,
Z-Image and MiniMax-H3. Their blocks run among the model's in the same steps, and nothing
of them goes through the pipe but, once, the rows to go by. The program tells of the file
first, whose weights may be in int8 or in 16 bits, and then of its part in a sequence:

```
{"do":"control","name":7,"model":"/path.safetensors"}           -> {"event":"control"}
{"do":"hold",..,"controls":[{"control":7,"strength":0.8,"after":[0,2,4],"rows":[4096,129]}],"bytes":n}
                                                                -> {"event":"held"}
```

`after` names the blocks of the model's last list, one after another, that those of the
file follow: what these make is added there, `strength` times. The rows have what the
file's input layer takes for each row of the output's picture or video, a latent and
what else its channels hold, such as a mask, and follow those of what is `given`. A step
of such a sequence is as any other. For steps without the ControlNet the program holds the
sequence once more without it. A file that is written after the program told of it keeps the
sequences that go by it from their steps, and no others. Once the program has told of it
again, it holds them anew.

A program that changes rows between blocks in another way runs the blocks and
computes the layers around them itself. Such rows go through memory that it makes and
both map, as a pipe takes twice as long for them:

```
{"do":"share","name":"/name","size":n}                          -> {"event":"shared"}
{"do":"blocks","held":2,"sigma":0.8,"schedule":[..],"list":"transformer_blocks",
 "first":3,"end":5,"rows":[5153,4096],"type":"BF16"}            -> {"event":"blocks"}
```

The memory begins with the residual of all rows of the sequence, or of those that the
file's `list` of blocks is for, in `BF16` or `F32`. Blocks `first` to before `end` run
over it, and it has what they come to. The sequence is one without ControlNets. The program may unlink the name once it is
shared.

## A text encoder

```
{"do":"see","set":1,"shape":[1,1024,1024],"bytes":n}            -> {"event":"seen","shape":[4,1024,4096],"bytes":n}
```

What the file's vision tower makes of a picture, or of the next two frames of a video
together: `shape` is frames, height and width, the sides multiples of 32, and the values
after the line are [frame][row][column][color], from 0 to 255 and rounded to whole ones.
The answer is [4][token][value], a token for 32 x 32 pixels, row by row: the rows that go
into the first layer for these tokens, and what they gain after the first, the second and
the third. The program puts them into a prompt's rows as below, of as many prompts as it
likes: the command keeps none, but the tower for the next one until an `encode` or a
`shrink`. It must be in 16 or 32 bits.

```
{"do":"encode","set":1,"rows":[40,4096],"layers":[36],"shown":[3,4],"features":3,"bytes":n}
                                                                -> {"event":"states","bytes":n}
```

After the line come the rows that go into the first layer, three places for each, and
what the vision tower adds to the rows `shown` after each of the first `features`
layers, [layer][of `shown`][value]; both members are left out for a text without
pictures. The states, before any last norm, are [of `layers`][row][value], after so many
layers each.

## An autoencoder

```
{"do":"decode","set":1,"shape":[64,64,64],"bytes":n}            -> {"event":"decode","shape":[..],"bytes":n}
{"do":"encode","set":1,"shape":[4,1024,1024],"bytes":n}         -> {"event":"encode","shape":[..],"bytes":n}
```

One latent or picture, video or sound at a time, its axes and its range as ComfyUI's
own model of the file has them (`runtime/diffusion/Autoencoder.hpp`).

## Memory

```
{"do":"drop","name":2}                                          -> {"event":"dropped"}
{"do":"shrink","wanted":n}                                      -> {"event":"shrunk","freed":n}
```

`drop` forgets a sequence, or a set of weights or a ControlNet with the sequences held
with it.
`shrink` gives back so many bytes of the blocks in memory or more, if there are as
many; they are read again when a step needs them. The command takes no more memory for
blocks than macOS would give without compressing any, but a program that is short of
memory for something else has to ask.
