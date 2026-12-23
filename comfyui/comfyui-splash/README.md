# Splash for ComfyUI

Runs diffusion models by [Splash](https://github.com/incoai/splash)'s engine inside ComfyUI, on a
Mac. Three nodes take the place of ComfyUI's loaders, and everything else stays as it is, LoRAs,
ControlNets, inpainting and merges too:

- *Load Diffusion Model (Splash)*
- *Load CLIP (Splash)*
- *Load VAE (Splash)*

## Install

It is a part of Splash, and `splash comfyui`, or *Open ComfyUI* under the app's image and
video models, opens your ComfyUI with it: nothing has to be installed. Then ComfyUI's own loaders use
Splash too ([ComfyUI](../../docs/generate.md#comfyui)).

To have it in a ComfyUI that you start yourself:

1. Install the Splash app into *Applications*. It takes one later than 1.9.1.
2. Put this folder, `comfyui-splash`, into the `custom_nodes` folder of ComfyUI. It needs no Python
   packages of its own.
3. Quit ComfyUI and start it again.

It needs a Mac with an M3 or newer and macOS 26.4 or later, and ComfyUI 0.49.0, with which it is
tested, or later. An older ComfyUI that does not have all the models below cannot load it.

Then open one of its workflows and run it: *Templates*, then *Splash* under *Extensions*, the last
group on the left. Below the loader it says who computes:

- `Splash computes: step 3 of 8, 1.26 s a step`, and in the end `Splash computed 8 steps`: all is
  well.
- `ComfyUI computes this: ...`: and then why. A notice says what to do about it. Without Splash
  everything still works, as slowly as with ComfyUI's own loaders.

ComfyUI's log says the same, and `Found Splash` with the version and the place of the one it uses:
the first of the app in *Applications*, in your own or the Mac's, and `splash` in the PATH that is
new enough. The environment variable `SPLASH_ENGINE` names another one, and then no other is tried.

## Use

The ready workflows are one for each model, called by its name, which makes what `splash generate`
does unless asked otherwise. *Edit* changes a picture that you give, two more make a video from
pictures, and *MiniMax-H3-Video-Fast* one in 2 steps, decoded with a VAE that is faster and less exact.
Each is one block with the prompt, the size and the seed, and for a video a switch for sparse attention. The icon at its corner opens it: inside are
the loaders, the LoRAs with their strengths, the noise levels and the sampler, to change as you like.

In a workflow of your own, put the three loaders in the place of ComfyUI's.

Models: Qwen-Image-2.1, Z-Image, Ideogram 4.6, MiniMax-H3 and MiniMax-H3-Image. The files whose
weights are in int8 are the fastest (their names end in `int8_convrot`); those in 16 bits, GGUF, fp8
and fp4 work too, of which [these have been tried](../../docs/comfyui.md#gguf-fp8-and-fp4). *Load Diffusion
Model (Splash)* lists the GGUF files of the folder `diffusion_models` and needs no other pack for them.
*Load CLIP (Splash)* does so for `text_encoders`, where Z-Image's (Qwen3 4B) is the one that works: a
GGUF of the other models' encoder has a part of it in another file. What Splash cannot compute, ComfyUI
does. [ComfyUI](../../docs/comfyui.md) says how the two work together, which way each of
ComfyUI's nodes goes, and what has been measured.

ControlNets: Splash computes the *Fun ControlNets* for Qwen-Image-2.1, Z-Image and MiniMax-H3, also
several at once, with masks and for a part of the steps. Load one by ComfyUI's *Load Model Patch*,
from `models/model_patches`, and apply it by *Apply Fun ControlNet* or *Apply MiniMax H3 Fun
ControlNet*. Of Qwen's and MiniMax-H3's take the file in int8, as of the models.

*Splash Options* goes between any loader of the diffusion model, ComfyUI's own too, and what comes
next, and is saved with the workflow. Two of them behind one loader compare two ways:

- *attention_activations*: what the attention rounds to, 8 or 16 bits; *Default* as the file asks.
- *neural_engine*: whether the Neural Engine takes a share of the steps.
- *sparse_attention*: whether a video of MiniMax-H3 is made sooner, with other details.
- *weights*: whether those of a GGUF, fp8 or fp4 file are multiplied in 16 bits, *As in the file*, or in
  8, which is faster on an M5 or newer and rounds them once more. Other files are computed as they are.

*Fuller Prompt (Splash)* has the chat model that runs in Splash write a prompt out in full, as the
models of MiniMax and Ideogram expect it.

Steps, LoRAs, samplers and all else are ComfyUI's own nodes.
