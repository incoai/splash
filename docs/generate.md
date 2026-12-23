# Videos and images

Splash makes images, and videos with sound, on this Mac. Neither a server nor a
language model has to run for it. There are three ways:

- **On a page.** `splash create` opens one in your browser, for a prompt, a model
  and a size: the way for a first try. [On a page](#on-a-page)
- **In ComfyUI.** `splash comfyui` opens the ComfyUI you have with Splash behind its
  loaders, so that your workflows run faster as they are. [ComfyUI](#comfyui)
- **By a command**, which has [all options](#options):

```sh
splash generate 'a red fox in snow' --model Comfy-Org/Z-Image-Turbo --output fox.png
splash generate 'waves break on black sand at dusk' --output waves.mp4
splash generate 'She turns and laughs.' --first-frame photo.heic --size 480x832 --output laugh.mp4
```

The last starts from the photo itself, cropped to the video's size: hence the
upright `--size` for an upright photo.

Begin with `Comfy-Org/Z-Image-Turbo`. It is the smallest download, and its license
allows commercial use. A server makes images and videos too, over
[its API](api.md#images-and-videos), if it is started with `--generation`.

## Models

| `--model` | Makes | Steps | Download | [License](#licenses) |
| --- | --- | ---: | ---: | --- |
| `Comfy-Org/Z-Image-Turbo` | images | 8 | 14.6 GB | Apache 2.0 |
| `Comfy-Org/Qwen-Image-2.1:Turbo` | images, [transparent](#transparent-images) ones too, and edits of images | 8, or [4](#steps) | 17.3 GB | research and evaluation |
| `ideogram-ai/Ideogram-4.6-dev-Comfy` | images, lettering among them, and [edits](#edits-by-ideogram) that keep the rest as it is | 12 | 19.3 GB | non-commercial, or a revenue below US$1 million; accepted first |
| `Comfy-Org/MiniMax-H3-Image` | images, and edits of images | 6 | 49.3 GB | none for the EU, UK, South Korea and US |
| `Comfy-Org/MiniMax-H3` (default) | videos | 6, or [2, 4 or 8](#steps) | 58.4 GB | the same |
| `Comfy-Org/MiniMax-H3:Ref2VA` (default with `--reference`) | videos [from references](#references) | 6 | 55.5 GB | the same |

The first run of a model downloads it into the Hugging Face cache, having
checked the GPU, said the size and the license, and made sure of the room for it.
The Mac does not go to sleep by itself meanwhile. MiniMax's
models share most of their files: beside `Comfy-Org/MiniMax-H3` the one for
references takes 22.9 GB more, and the image model 22.2 GB. Ideogram's shares
its text encoder with Qwen-Image-2.1, beside which it takes 9.9 GB more. These are
int8 weights, and each model also comes [in 16 bits](#16-bit-weights).

**Delete…** on the app's Server page deletes a model, but for the files that another
one uses. With Homebrew's Splash alone, this does the same:

```sh
SPLASH="$(brew --prefix splash)/libexec"
"$SPLASH/python/bin/python3" -s -B "$SPLASH/install/models.py" --model Comfy-Org/Z-Image-Turbo remove
```

### Licenses

Read the license before you publish or sell what a model makes: it can reach to
that, as MiniMax's says that it does. It is the same in ComfyUI and over the API.

- [Z-Image](https://github.com/Tongyi-MAI/Z-Image/blob/main/LICENSE): Apache 2.0,
  which allows commercial use.
- [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE):
  for research and evaluation alone. Commercial use takes a separate license from Qwen.
- [Ideogram 4.6](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL):
  for non-commercial use, and for commercial use by those whose revenue is below US$1
  million a year, but not for a commercial service that gives others the model, as over
  an API. Without commerce others may be given it, as a service too, on the conditions
  of the license's section 3.
- [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and
  [MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE):
  everywhere but in the European Union, the United Kingdom, South Korea and the United
  States, where the models and what they make take a
  [separate license](https://platform.minimax.io/h3-license) from MiniMax.

Hugging Face gives Ideogram's model only to those who have accepted its license:
open its [page](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), sign in
and accept it there, then run `hf auth login` with a token of the same account that
may read gated repositories, or set `HF_TOKEN`. Until then an installation stops
before it has downloaded anything, and says so. Where `HF_ENDPOINT` names another
Hub, as a mirror, the token goes there, but to one on another computer only over
`https`: over `http` it gets none, and what needs one is refused.

## On a page

`splash create` opens a page in your browser that makes images and videos: a prompt,
the model, its [steps](#steps), a shape and a size, a video's length, and a picture to
edit or that a video starts from. **Generate in Browser**, under the app's
image and video models, opens it with the one picked. It is for a first try and has no more than that. A language model that runs goes on
beside it, and both then share the GPU.

An image that was made can be dragged onto the box below, to change it or to start a
video from it. What was made stays on the page until that is closed, so download what
you want to keep. Closing it stops what is being made, and Ctrl+C in the terminal ends
the server behind it, which this Mac alone can reach.

A model that is not installed is at the end of the list, with the size of its
download, and a number of steps that needs more files says how much that is.
*Generate* then asks once whether to download it first, shows how far it is, and goes on
to make the image or video. *Stop* ends it, and the files that are whole by then stay.
It says before if the disk has no room for it, and where to accept a license that
Hugging Face asks for. Nothing is downloaded without that click, and no other page can
have this server do it.

| Option | Purpose |
| --- | --- |
| `--port PORT` | Its port: by default 8100, or the next one if another program has that. |
| `--model ID` | The model that the page begins with. |
| `--no-browser` | Say where the page is, and open no browser. |

A second `splash create` shows the page of the first.

## ComfyUI

`splash comfyui` opens the ComfyUI you have on this Mac with Splash in it, and so
does **Open ComfyUI** under the app's image and video models, on the picked one's workflow.

- ComfyUI's *Load Diffusion Model*, *Load CLIP* and *Load VAE* use Splash for the
  models that it knows, so that your workflows run faster as they are. Under each
  of them the page says who computes, and why where that is ComfyUI. An option you
  set there, such as a `weight_dtype`, leaves the model to ComfyUI, and a notice says
  that this is slower.
- GGUF files work too: *Load Diffusion Model (Splash)* lists them and needs no pack, and
  so does *Load CLIP (Splash)* for Z-Image's text encoder, the one that a GGUF works for.
  *Unet Loader (GGUF)* and *CLIPLoader (GGUF)* of the pack ComfyUI-GGUF, if you have it,
  use Splash as well. [Which files](comfyui.md#gguf-fp8-and-fp4) have been tried, and how
  fast each is.
- The models that `splash generate` or the app has downloaded are in the lists of
  these nodes. They stay where they are, and nothing is downloaded or copied again.
- A workflow that lacks files of a model that Splash knows asks once, as it opens,
  whether Splash is to download them: how much that is, how much room there is, the
  model's license, and what of the workflow Splash does not have. Where this Mac has
  the same models in other weights, it names these files instead of asking. Only a yes
  downloads anything. A small window shows how far it is and can stop it; the files
  that are whole by then stay. The files are then in the lists at
  once. *Download Missing Models with Splash*, in ComfyUI's menu under *Splash*, asks
  again. A model whose license has to be accepted first can be downloaded in the app,
  with the account signed in to there, or here after `hf auth login`.
- The node *Splash Options* behind any of the loaders has what else Splash can be
  told: what the attention computes in, whether the Neural Engine takes a share,
  sparse attention, and what the weights of a GGUF or fp8 file are multiplied in.
  All other options of `splash generate` are nodes too
  ([which](comfyui.md#the-options-of-splash-generate)).
- Under *Templates*, then *Splash* in the last group, *Extensions*, are Splash's
  workflows: one for each speed of each model, and those that edit an image or make a
  video from images.

It finds the ComfyUI of the Mac app Comfy Desktop, with the arguments, models and
folders that the app gives it, and a folder `ComfyUI` in your home folder, in one of
the folders there or where `comfy-cli` makes it. Of several it opens the one that ran
last, and from then on that one; while its folder is not there, as on a disk that is
away, it says so and opens another. Where there is none it says where to get it, and
asks for the folder of one that lies elsewhere. It needs ComfyUI 0.49.0 or later.
Ctrl+C in the terminal ends it.

| Option | Purpose |
| --- | --- |
| `--folder DIR` | The folder of the ComfyUI to open, remembered from then on. |
| `--python FILE` | The Python it runs with, remembered too: by default that of the environment in its folder (`.venv` or `venv`), or of the one your shell is in. |
| `--port PORT` | Its port: by default 8188, or the next one if another program has that. |
| `--preset NAME` | Open one of Splash's workflows, such as `Qwen-Image-2.1-Turbo`; `--help` lists them. |
| `--model ID` | Open Splash's workflow for this model. |
| `--splash-nodes-only` | Leave ComfyUI's own loaders as they are. Splash then computes only what its own load. |
| `-- ARGUMENTS` | Arguments of ComfyUI's own, as in `splash comfyui -- --listen`. |

Splash writes nothing into ComfyUI's folder: it names its nodes and models in a file
of its own (`--extra-model-paths-config`), so that ComfyUI opened in another way is
as it was. A copy of the nodes in ComfyUI's `custom_nodes` leaves the place to
Splash's while Splash runs it, but *Templates* then lists Splash's workflows twice.
[ComfyUI](comfyui.md) says how the nodes work, and what of a workflow
Splash computes.

## Time and memory

It needs what Splash needs, an M3 or newer on macOS 26.4 or later. It reads the
model from the SSD as it computes, so a video takes a few GB of memory; only
where the drive does not keep up, for a small image or on an external one,
does it keep a part of the model in memory that is free. It refuses only a size
or a length whose own working memory is more than the GPU may use.

| Time, with the Mac to itself | M5 Pro, 16-core GPU, 48 GB | M6, 12-core GPU alone, 24 GB | Memory |
| --- | ---: | ---: | ---: |
| Image of 1024x1024 by MiniMax-H3-Image | 10 s | | 9 GB, where it is free |
| The same of 2048x2048 | 25 s | | 2.4 GB |
| Image of 1024x1024 by Qwen-Image-2.1 | 12 s | 20 s | 3.4 GB |
| The same of 2048x2048 | 59 s | 1 min 40 s | 3.3 GB |
| The same with `--steps 4` | 38 s | | 4.1 GB |
| 5 seconds of video at 832x480 | 2 min 8 s | 3 min 33 s | 4.3 GB |
| The same with `--steps 2 --fast-decoder` | 42 s | 1 min 12 s | 3.7 GB |
| 5 seconds of video at 1344x768 (the M5 Pro's GPU alone) | 9 min 13 s | 13 min 10 s | 6.5 GB |
| The same with `--steps 2 --fast-decoder` | 2 min 49 s | 4 min 25 s | 6.0 GB |

The videos were timed with `--attention-activations int8`. By default a video's
attention computes in `bf16`, which is [more exact](#what-attention-computes-in)
and takes longer, the more so the larger the video: at 832x480 a step takes the
M5 Pro about 25 s in place of 20, and the 32-core GPU of an M5 Max alone 13 s in
place of 10, and at 1344x768 60 s in place of 39.

Frames and references add to it. For Qwen-Image-2.1 an image to edit takes 1 GB
more, and each further one 1.3 GB, and each of them about another GB where all
of the model attends in 16 bits, as on an M3 or M4. The first output of a size
takes up to a few seconds longer, as Splash finds out meanwhile what to give the
Neural Engine (`--disable-ane`). The GPUs of the M3 and M4 have no matrix units:
for each of its cores such a GPU takes about eight times as long as an M5's, and
there the Neural Engine does most of the work. A 10-core M4 made the image of
1024x1024 by Qwen-Image-2.1 in 42 seconds, and in 2 min 36 s on the GPU alone.

## Options

| Option | Purpose |
| --- | --- |
| `--output FILE` | The `.mp4` or `.png` to write. By default one named by the time, in the working directory. |
| `--size WxH` | Sides in multiples of 32 pixels, up to 16,384: 832x480 by default for a video, at most the 1,032,192 pixels of 1344x768, and 2048x2048 for an image, at most 20,000,000, or 4,300,800 by Qwen-Image-2.1. Z-Image Turbo makes 1024x1024 by default, and at most 4,194,304. An edit has as many by default, in the shape of the first image. By Ideogram an image has at most the 16,777,216 pixels of 4096x4096, each side from 256 to 8,192 and at most 6 times the other, and an edit by default the [size of the first image](#edits-by-ideogram). |
| `--seconds S` | A video's length, 5 by default and at most 15. The model makes 17 n + 5 frames at 24 a second, the fewest that last as long: 124 for 5 seconds. |
| `--steps N` | In how many [steps](#steps) to make it: a video in 2, 4, 6 or 8, by default 6, and from references always; an image by Qwen-Image-2.1 in 8, the default, or 4; by Z-Image Turbo in 8. |
| `--seed N` | Which noise to start from, random by default; each run says its seed ([what it makes again](#the-same-seed)). As in torch, only its low 32 bits count. An edit's noise depends on its images too, as Qwen-Image-2.1 edits an image badly from the noise it was made from. |
| `--first-frame FILE`, `--last-frame FILE` | Images the video starts from and ends on, one or both, of any format macOS reads, each scaled to cover the video's size and cropped about its centre. |
| `--keyframe FILE=SECONDS` | An image the video passes through at that time ([Images at a time](#images-at-a-time)). Repeat it for several. |
| `--reference FILE` | An image, video or sound to make the video from, or an image to edit. Repeat it for several; their order counts ([References](#references)). |
| `--no-snapback` | Keep all pixels of an edit by Ideogram as the model made them ([Edits by Ideogram](#edits-by-ideogram)). |
| `--fast-decoder` | Decode a video's pixels with [another decoder](#the-fast-decoder), about 4 times as fast, with small faults at strong edges. |
| `--sparse-attention` | Denoise a video sooner, the longer and larger the more, with [other details](#sparse-attention). |
| `--adapter FILE[=STRENGTH]` | A LoRA of the model, a `.safetensors` file ([which ones](#adapters)), at a strength of 1 unless given. Repeat it for several. |
| `--rewrite` | Make nothing, but have a chat model write the prompt out in full for a model of MiniMax's or Ideogram's, and print it ([A fuller prompt](#a-fuller-prompt)). |
| `--port PORT` | With `--rewrite`, the port of the server that runs the chat model: `SPLASH_PORT` or 8000 by default. |
| `--attention-activations int8\|bf16` | What the model's attention computes in on an M5 or newer, in place of what its file states ([below](#what-attention-computes-in)). |
| `--disable-ane` | Compute on the GPU alone. By default the Neural Engine takes the part of the work with which a generation is fastest, which the first one of a size finds out. |
| `--json` | Print the progress and the result as JSON lines. |
| `--preview` | With `--json`, name after each step a small image or video of what is being made ([below](#output)). |

A prompt that starts with a dash goes last, after `--`.

The prompt reaches the model as it is. The models expect a detailed description
of all that is seen and heard, in English:
[MiniMax's guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
shows how to write one, and `--rewrite` has a chat model do it.

The video models were made for a shorter side of 480 or 768 pixels. A much
smaller video comes out with patches of wrong colors once it lasts a few
seconds: at 320x192 in 6 steps, and in 2 steps a few even at 448x256.

MiniMax gives its image model's working range as 4 to 20 megapixels. The
default is the least of it; `--size 1024x1024` is faster, but can garble small
lettering. Qwen recommends 2048x2048, 2400x1792, 2528x1696 and 2752x1536 for its
model, and the last three upright. Z-Image was made for any shape of as many pixels
as 512x512 to 2048x2048 have. It reads English and Chinese, and letters in both.

## 16-bit weights

The models above hold their weights in int8, with a scale for each row of a
matrix. The same models are published in 16 bits too, without that rounding, and
`BF16` in the name takes those:

```sh
splash generate 'a red fox in snow' --model Comfy-Org/Qwen-Image-2.1:Turbo-BF16 --output fox.png
```

| `--model` | Download | Beside the int8 model | Memory |
| --- | ---: | ---: | ---: |
| `Comfy-Org/MiniMax-H3:BF16` | 106.0 GB | 100.5 GB more | 5.8 GB |
| `Comfy-Org/MiniMax-H3:Ref2VA-BF16` | 103.1 GB | 100.5 GB more | 5.8 GB, and what the references add |
| `Comfy-Org/MiniMax-H3-Image:BF16` | 92.9 GB | 91.7 GB more | 2.7 GB |
| `Comfy-Org/Qwen-Image-2.1:Turbo-BF16` | 32.5 GB | 31.8 GB more | 3.5 GB |
| `Comfy-Org/Z-Image-Turbo:BF16` | 20.7 GB | 12.3 GB more | 3.4 GB |
| `ideogram-ai/Ideogram-4.6-dev-Comfy:BF16` | 36.4 GB | 36.1 GB more | 3.6 GB |

The text encoder, the denoiser and a video's two decoders are other files, and
the rest, such as the adapters and the sound's decoder, is shared with the int8
model, of Z-Image the text encoder too, which has 16 bits in both. Among
themselves MiniMax's three share the text encoder of 51.5 GB: beside
`Comfy-Org/MiniMax-H3:BF16` the one for references takes 42.2 GB more, and the
image model 41.4 GB. Ideogram's shares Qwen's of 17.5 GB, and takes 18.9 GB more
beside it.

They take the same options and run only if they are named. Their weights need no
int8 activations: what goes into a matrix stays in 16 bits, and so does a LoRA.
Attention goes by the file here too ([below](#what-attention-computes-in)): with
`--attention-activations bf16` MiniMax-H3-Image's rounds nothing to 8 bits either.
The Neural Engine, which multiplies int8 alone, takes no part of them.

The memory is that of 5 seconds of video at 832x480 and of an image of 2048x2048,
where the drive keeps up. That has twice as much to read for each block: 0.77 GB
for one of the denoiser and 0.98 GB for one of the text encoder in MiniMax's
models, and 0.35 to 0.51 GB in the others. While either runs, two of its blocks are
in memory at the least, and the LoRA of a video's steps takes twice as much too.

## Transparent images

Qwen-Image-2.1 makes an image with a transparent background, such as a sticker
or a logo, if the prompt begins and ends with the sentences Qwen gives for it:

```sh
splash generate 'This is an RGBA image with transparency. A paper crane, folded from a map. The image has alpha channel and the background is transparent.' \
  --model Comfy-Org/Qwen-Image-2.1:Turbo --output crane.png
```

It also takes the transparency of an image it edits.

## References

A reference is a file the model works from: a person, a place, a movement, a
voice. The prompt calls each by its kind and its number among those of its kind,
in the order given:

```sh
splash generate 'The dog of <Picture 1> runs along the beach of <Video 1>, to the music of <Audio 2>.' \
  --reference dog.heic --reference beach.mov --reference music.m4a --output run.mp4
splash generate 'Take the headphones off the man in <Picture 1>, and keep all else as it is.' \
  --model Comfy-Org/MiniMax-H3-Image --reference man.png --output bare.png
splash generate 'Put the hat of <image2> on the man in <image1>.' \
  --model Comfy-Org/Qwen-Image-2.1:Turbo --reference man.png --reference hat.png --output hat.png
splash generate 'Change the coat in image 1 to deep green, and keep everything else.' \
  --model ideogram-ai/Ideogram-4.6-dev-Comfy --reference portrait.png --output green.png
```

A video's own sound is a reference too, and takes a number: `beach.mov` is
`<Video 1>`, its sound `<Audio 1>`, and `music.m4a` therefore `<Audio 2>`. For
Qwen-Image-2.1 the prompt calls the images `<image1>`, `<image2>` and so on, and
for Ideogram `image 1`, `image 2`. Each run says which file is what.

| | Video from references | Edit by MiniMax-H3-Image | Edit by Qwen-Image-2.1 | Edit by Ideogram 4.6 |
| --- | --- | --- | --- | --- |
| Files | up to 12: 9 images, 3 videos and 3 sounds, a sound only beside an image or a video | up to 16 images | up to 10 images | as many images as have 20,971,520 pixels together |
| Length | 2 to 15 seconds each, and all videos together, and all sounds, at most 15; cut to the length of the video made | | | |
| Shape | sides of 32 pixels at least, one at most 4 times the other | the same | any up to about 256 times as long as wide; one more than about 8 times as long needs a `--size` below the default, such as 4096x320, or its ends come out ragged | sides from 256 to 8,192 pixels, one at most 6 times the other |
| Images are read | with a shorter side of 1024 pixels, or 2048 for a video whose own is above 544 | as they are if their shorter side is from 1024 to 2048 pixels, else at the nearer of the two | in their own shape, at as many pixels as 1024x1024 has | at their own size, down to whole 32 pixels a side and to at most as many as 4096x4096 has |
| Videos are read | at 24 frames a second, in their own shape at about the size of the video made | | | |

They may be of any format macOS reads. A video has the default size or that of
`--size`, whatever the references', and takes no `--first-frame`,
`--last-frame` or `--keyframe` beside them: give the image as a reference, and write that the
shot begins from `<Picture 1>` or ends on it. MiniMax's
[guide for references](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
says how to write such a prompt. For an edit too, a description of the whole
image works better than a short instruction.

The model computes on a reference as on what it makes: a video as long as the
one made more than doubles the work, and an image beside a video of 1344x768
adds as much as two more seconds of it would. So try a prompt at 832x480 first.

## Edits by Ideogram

An edit by Ideogram's model has the size of the first image, whatever that is, and
its very pixels where nothing changed:

```sh
splash generate 'Make the hat bright red, and keep everything else.' \
  --model ideogram-ai/Ideogram-4.6-dev-Comfy --reference input.png --output red.png
splash generate 'Add a feather to the hat, and keep everything else.' \
  --model ideogram-ai/Ideogram-4.6-dev-Comfy --reference red.png --output feather.png
```

The model makes the whole image anew, at sides cut to whole 32 pixels, so even what
the prompt leaves alone would come out a little different, and more so with each
edit of an edit. Splash therefore brings its image back to the size of the first,
as Ideogram's own program does, and takes from that one all pixels but those around
a change, into which they fade over 60 pixels. A pixel counts as changed where its
colors, blurred, differ by 15 of 255 or more. An edit that changes the whole image
only a little, such as a slight change of style, is partly taken back by this:
`--no-snapback` leaves all pixels as the model made them, at the size of the first
image. With a `--size` other than that one's the edit has the size asked for, and
nothing is taken from the image.

## Captions for Ideogram

Ideogram's model takes a prompt in plain words, but was trained on captions in JSON,
and follows those better: `--rewrite` writes one ([A fuller prompt](#a-fuller-prompt)).
It has a sentence for the whole, the background, and an entry for each object and
each lettering, which gives the letters to the character:

```json
{"high_level_description":"A travel poster of a red fox on a snowy hill at dusk.","compositional_deconstruction":{"background":"A teal sky over smooth snow in flat shapes.","elements":[{"type":"obj","desc":"A red fox sitting upright in the lower half."},{"type":"text","text":"WINTER","desc":"Large cream capitals at the top."}]}}
```

For an edit it says what is to change and what is to stay. Ideogram's
[guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md) has
all of its fields. The model reads at most 2,048 tokens, the longest prompt that
Splash takes for it. If a caption by `--rewrite` is longer, stderr says so, and with
`--json` the `warning` of the `rewritten` event.

## Continue or edit a video

A new video goes on from another without a jump where it starts from that one's
last frame, saved as an image:

```sh
splash generate 'The man lowers the violin and laughs.' --first-frame last.png --output laugh.mp4
```

The model then knows nothing of the movement and the sound before it. Of the
video itself, given as a `--reference`, it knows both, and goes on from it with
a small jump at the join, but only if the prompt describes the people, the place
and the whole shot, as MiniMax's guide for references does. With a short prompt
it mostly makes the video it is given once more, even if the prompt opens with
MiniMax's words for it: `[video continuation] The target video continues from
the end of <Video 1>.`

To change a video, say in plain words what is to be different:

```sh
splash generate 'Make it winter in <Video 1>: snow lies on the street.' \
  --reference violin.mp4 --output snow.mp4
```

## Images at a time

`--keyframe` puts an image anywhere in a video, with or without a first and a
last frame:

```sh
splash generate 'A fox sits in the snow, lies down to sleep, and wakes.' \
  --first-frame sitting.png --keyframe asleep.png=2.5 --last-frame sitting.png
```

The prompt can refer to the images as `<Picture 1>`, `<Picture 2>` and so on,
in the order of their times. The video shows each on one frame and moves on from
it: the frame nearest its time that holds an image as well as the first and the
last do, which is at most two away. Two images need a quarter of a second
between them.

The models were released for a first and a last frame, and reach an image
between them as faithfully. Like those two, the images must belong together:
between images of two places the video cuts from one to the other. With more
time than the change needs, it holds still.

## A fuller prompt

With `--rewrite` the command makes nothing: it has the chat model of a running
`splash serve` write the prompt out as MiniMax's or Ideogram's models expect it, and
prints that, to be read and changed before it is used:

```sh
splash serve --model mlx-community/Qwen3.6-35B-A3B-4bit   # in another terminal
splash generate 'waves break on black sand at dusk' --rewrite > waves.txt
splash generate "$(cat waves.txt)" --output waves.mp4
```

Name the `--model` that is to make the output, which is installed first where it is
missing, every `--reference` in the order of the generation, and for a video its
`--size`, `--seconds`, `--first-frame` and `--last-frame`: the prompt is written for
them, but never for a `--keyframe`. The chat model is shown the images, so one that
reads none is refused where there are any. Of a video or a sound it is told the
label, the kind and the length alone: say in the prompt what of it counts, such as
`the way the camera moves in <Video 1>`.

An image's prompt is written for a shape: for an edit, and for Ideogram's model, that
of the `--size`, or the one the chat model finds without. For an image by MiniMax's
model without references the chat model chooses it whatever the `--size`: one of 1:1,
5:4, 4:3, 3:2, 16:9, 21:9, 4:5, 3:4, 2:3 and 9:16. Stderr says which, with a `--size`
of that shape to make the image at. With `--json` the `ratio` of the `rewritten`
event says it too, which is null for a video.

Any chat model `splash serve` runs will do. It is sent what MiniMax publishes: for
a video the guide above, with the [guide for references](#references) where it is
made from them, and for an image the request of its own
[MiniMax-H3-Image-PE](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image-PE),
which was trained to answer it, as other models were not. The request for an edit,
published beside it, is meant for any chat model that reads images, and so are the
two requests of [Ideogram's](https://github.com/ideogram-oss/ideogram4.6), for an
image and for an edit, which come with Splash. On the M5 Pro above the model of the
example takes 10 to 25 seconds for MiniMax's, most of it reasoning. The server goes
on running, with its model in memory: stop it, or have it
[release the memory](api.md#endpoints), before the generation.

## Steps

By itself a model takes many steps from noise to an image or a video. Distilled for
so many, it takes few. Qwen-Image-2.1 Turbo and Z-Image Turbo are that for 8 steps,
and an adapter makes a model so for others:

| Model | `--steps` | Adapter |
| --- | ---: | --- |
| MiniMax-H3 | 2 | [pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3) |
| | 4 | LightX2V's [MiniMax-H3 Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) |
| | 6 (default) | [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex) |
| | 8 | MiniMax-H3 Turbo |
| Qwen-Image-2.1 | 4 | Lightning v2 RL |
| | 8 (default) | none |

MiniMax-H3's come with the model. LightX2V's
[Lightning v2 RL](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning-v2-RL),
which has the license of Qwen-Image-2.1, is downloaded the first time that `--steps 4`
is asked for: 1.6 GB, with what takes the Turbo's own distillation off it. From
then on it is a part of the model, and is deleted with it.

In 2 steps a video takes a little over half the time of 4, but fast motion smears
and it keeps less closely to a given first or last frame. The makers of that
adapter also warn that short prompts may turn out worse. A video from references
takes 6 steps, as an image by MiniMax-H3-Image does.

An image by Qwen-Image-2.1 in 4 steps takes about two thirds of the time of 8, 9
seconds at 1024x1024 on the M5 Pro above. In 15 pairs of images, of eight prompts,
large lettering, hands and an edit came out as well. Night scenes got more light,
and everything more texture, skin too much of it. What is small, touches or
overlaps came out worse: small writing, paper cranes, of which there were four in
place of three, and scissors, one pair of which ran into a crane. One of two
transparent images had smudges around its edge. So 4 steps suit drafts, and 8 the
rest.

## The fast decoder

A video's last step turns what the model made into pixels. `--fast-decoder` has
NVIDIA's [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) do
it, a smaller decoder distilled from the model's own. 5 seconds of video at
832x480 then decode in 5 seconds in place of 21 (M5 Pro with a 16-core GPU), of
the 2 min 8 s that the whole generation takes with `--attention-activations int8`.
It comes with the model.

It costs some quality. Of five videos decoded both ways, those of a sky,
a candle, a face and a dog in water looked the same at their own size. In that
of a shop front with a painted sign, strong edges broke where they crossed a
line of the decoder's grid, one every 128 pixels, and stayed so through the
video: a notch in a letter, a sharp-edged darker patch on a lintel, a white bar
turned grey. At 832x480 one has to look for them; at twice the size they show,
and at 320x192 the lines themselves do, as steps in a plain sky. So it suits
drafts, and the model's own decoder text, buildings and what is to be kept.

## What attention computes in

In a model's attention each part of an image or a video looks at all the others,
so it takes the more of the time, the larger the output. On an M5 or newer it may
round what it computes with to 8 bits (`int8`), which is faster, or keep 16
(`bf16`), which is more exact. A model's file names the blocks that are to attend
in 8 bits, and Splash goes by that:

| Model | By default |
| --- | --- |
| `Comfy-Org/MiniMax-H3`, `Comfy-Org/MiniMax-H3:Ref2VA` | `bf16` |
| `Comfy-Org/MiniMax-H3-Image` | `int8` |
| `Comfy-Org/Qwen-Image-2.1:Turbo` | `int8`, and `bf16` in the first of its 32 blocks |
| `Comfy-Org/Z-Image-Turbo` | `bf16` |
| `ideogram-ai/Ideogram-4.6-dev-Comfy` | `int8` in 27 of its 34 blocks, and `bf16` in the others |

Of the files [in 16 bits](#16-bit-weights) MiniMax-H3-Image's names all its blocks
too. Those of MiniMax-H3, Qwen-Image-2.1 and Z-Image name none, so that these models
attend in `bf16`.

`--attention-activations bf16` has every block compute in 16 bits, and `int8`
those that the file names in 8, or all of them where it names none, as a
video's. An M3 or M4 always computes in 16 bits, which is faster there. Each
generation says what it does, on stderr. The option changes nothing else: the
denoiser's other products and a video's decoder round to 8 bits where their
weights have 8, and so does the Neural Engine's share (`--disable-ane`), but the
text encoder never does.

## Sparse attention

At each step every spot of a video looks at every other, and at 1344x768 that
takes most of the time. With `--sparse-attention` it looks at the fifth of them
that matters most to it, and at summaries of the others, a method that follows
[Spark-H3](https://arxiv.org/abs/2611.24256). The first step, which
lays the video out, stays whole, and in 6 or 8 steps the second too. On a 48 GB M5
Pro with a 16-core GPU, 5 seconds at 832x480 with `--steps 2 --fast-decoder
--disable-ane` take 52 s in place of 63. With the Neural Engine, 3 seconds at that
size took as long either way. The gain grows with the size and length of the video:
of 5 seconds at 1344x768 each of the denoiser's blocks takes 1.1 s in place of 2.3 at
a sparse step, on the GPU alone. What a video is made from, its references, is always
looked at whole, so with large ones there is little to gain.

It makes another video of the same prompt and seed: the people, the place and what
happens stay, but details differ, such as where somebody looks for a moment, small
things on a table or the reflections in a window.

## The same seed

On one Mac the same request with the same seed makes the same output, byte for
byte but for a video's creation time, as long as the GPU and the Neural Engine
share the work alike, as the two round differently. Where they share it
otherwise the output differs in its details:

- The first output of a size, by a model with its LoRAs, finds out on the way
  what to give the Neural Engine. So does the first after an update of macOS.
- The first by a new Splash begins on the GPU alone while macOS compiles the
  Neural Engine's program, and so do later ones now and then, as macOS lets go of
  compiled programs.
- Where the GPU has come to take a tenth less time than when the share was found,
  as after other work on the Mac has ended, the next output finds it anew.
- After a failure of the Neural Engine the GPU goes on alone, which Splash says.

With `--disable-ane` none of these makes a difference. It takes longer.

## Adapters

`--adapter` takes a LoRA of the model that runs: matrices named `.lora_A` and
`.lora_B`, `.lora_down` and `.lora_up`, or `.lora.down` and `.lora.up`, with or
without an `.alpha`, or with the one that diffusers states in the file's
metadata. It may update the blocks and the layers around them, and those layers
and the blocks' norms also by differences (`.diff`, `.diff_b`). One of
Qwen-Image-2.1, of Z-Image or of Ideogram has the names of ComfyUI or of diffusers,
and one of MiniMax-H3 was made for ComfyUI, as most published ones are. A file that
holds anything else is refused, and the message names what. For MiniMax-H3:

- `2688 inputs in it, not 8` or `diffusion_model.time_embedder`: a LoRA of the
  whole model. Take its pruned conversion.
- `transformer_blocks`, `token_refiner.refiner_blocks`, `proj_in`, `norm_out` or
  `audio_proj_out`: a LoRA with the names of diffusers. Take its ComfyUI
  conversion.
- `.lokr_w1`, `.set_weight` and the like: a LoKr, or weights to put in the
  model's place, which Splash does not take.

## Output

The path of the output goes to stdout, once the file is there and whole, or the
prompt of `--rewrite`, and everything else to stderr. With `--json` stdout holds
a JSON object a line instead, the last of them `done`, `rewritten` or `error`:

```json
{"event": "progress", "stage": "read", "done": 0, "total": 2}
{"event": "reference", "path": "/Users/me/beach.mov", "labels": ["<Video 1>", "<Audio 1>"]}
{"event": "download", "repo": "Comfy-Org/MiniMax-H3", "done": 21000000000, "total": 56071751735}
{"event": "progress", "stage": "denoise", "done": 150, "total": 300}
{"event": "preview", "file": "/var/folders/k2/x7/T/splash-preview-HqW3f0/3.mp4"}
{"event": "done", "output": "/Users/me/waves.mp4", "seconds": 188.1}
{"event": "rewritten", "prompt": "A red fox stands in fresh snow...", "ratio": "3:2"}
{"event": "error", "message": "..."}
{"event": "error", "message": "the engine exited with status 70", "fault": "engine"}
```

A `reference` says what the prompt calls a file of `--reference`, and its sound
if it is a video with one. A `download` counts the bytes of a model whose files
are not all there yet. The stages of the `progress` are `read`, of the files of
`--reference`, `text`, `denoise`, `decode` and `write`, and `done` and `total`
count a stage's parts, which for `denoise` are the model's blocks at each step.
Where frames or references are given, `text` counts twice: the prompt, and then
those, from 0 again and to a total of their own. The `seconds` of `done` are how
long the engine took. An `error` with the `fault` `engine` is of an engine that
ended without an answer, as one that macOS kills for its memory. A failure exits
with status 1, a command line that asks for what cannot be made or written with
2, and Ctrl+C, which stops the engine and leaves no output, with 130. With
`--json` too, a command line that is refused, and what stops `splash` before the
generation starts, as an upgrade or a failed build, are told on stderr alone,
and a run that is stopped ends without a last event.

A `preview`, which `--preview` asks for, comes after each step of a model of
MiniMax's and shows what the output will be as far as that step can tell: the
first is blurred, and the last nearly the output. Its `file` is a `.png` or an
`.mp4` as the output is, at most 512 pixels a side, and a video's lasts as long
as the video, 6 images a second without sound. It stays until the next one is
named, and the last until the output is there. The CPU makes it, for 5 seconds
of video in about 3 seconds on an M5 Pro, while the GPU goes on with the next
step, which slows a generation by less than 1%.

## Credits

The engine is Splash's own. What it computes, and much of how, is the work of others:

- The models are by MiniMax, Qwen, Tongyi-MAI and Ideogram ([where and under which
  licenses](#licenses)), and most of the files that
  Splash takes by [Comfy-Org](https://huggingface.co/Comfy-Org).
- The adapters for few steps are [pi-H3](https://huggingface.co/Lakonik/pi-H3),
  [Pika H3 Flex](https://huggingface.co/Pika-Labs/Pika-H3-Flex), and
  [MiniMax-H3 Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) and
  [Lightning v2 RL](https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning-v2-RL)
  by LightX2V. [Kijai](https://huggingface.co/Kijai/MiniMax-H3_comfy) converted pi-H3 and
  the Turbo for 8 steps to the files that Splash takes.
- The fast decoder is NVIDIA's
  [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE). Previews are by
  Kijai's [taeh3](https://huggingface.co/Kijai/MiniMax-H3-TAE), after
  [TAESD](https://github.com/madebyollin/taesd).
- Sparse attention follows Spark-Attn, of [Spark-H3](https://arxiv.org/abs/2611.24256),
  in orders of the rows after [Sparse VideoGen](https://arxiv.org/abs/2502.01776).
- The int8 weights are rotated by the method of [ConvRot](https://arxiv.org/abs/2512.03673).
- Edits by Ideogram get the original's pixels back as in
  [Ideogram's own code](https://github.com/ideogram-oss/ideogram4.6), from which the
  requests for a fuller prompt come too.
- GGUF is the format of [llama.cpp](https://github.com/ggml-org/llama.cpp), whose kernels
  those that read it here follow.
- The nodes extend [ComfyUI](https://github.com/Comfy-Org/ComfyUI).

What of this is in Splash itself is in the
[third-party notices](../THIRD_PARTY_NOTICES), with its licenses.
