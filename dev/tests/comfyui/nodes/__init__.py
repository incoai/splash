"""Nodes for the tests, in place of text encoders, VAEs, pictures and other packs' patches."""

import copy
import functools
import json
import logging
import os
import uuid

import folder_paths
import node_helpers
import torch
from comfy.patcher_extension import CallbacksMP, PatcherInjection, WrappersMP
from safetensors.torch import save_file


def random(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def node(makes, **inputs):
    """A node of a function."""

    def of(function):
        return type(
            function.__name__,
            (),
            {
                "INPUT_TYPES": classmethod(
                    lambda cls: {"required": {k: (v,) for k, v in inputs.items()}}
                ),
                "RETURN_TYPES": (makes,),
                "FUNCTION": "make",
                "CATEGORY": "tests",
                "make": lambda self, **given: (function(**given),),
            },
        )

    return of


@node("CONDITIONING", tokens="INT", width="INT", seed="INT")
def Conditioning(tokens, width, seed):
    """No tokens: none at all, as Ideogram's unconditional pass has it."""
    return [[random((1, tokens, width), seed) if tokens else None, {}]]


@node("CONDITIONING", conditioning="CONDITIONING", values="STRING")
def Values(conditioning, values):
    """Sets values by name, of JSON in which {"random": [sizes], "seed": n} is a tensor."""

    def read(value):
        if isinstance(value, dict) and "random" in value:
            return random(value["random"], value.get("seed", 0))
        if isinstance(value, dict) and "tensor" in value:
            return torch.tensor(value["tensor"])
        if isinstance(value, dict):
            return {name: read(each) for name, each in value.items()}
        return [read(each) for each in value] if isinstance(value, list) else value

    return node_helpers.conditioning_set_values(conditioning, read(json.loads(values)))


@node("SIGMAS", sigmas="SIGMAS")
def Levels(sigmas):
    """Near ones that Qwen's own rounding of a level to 16 bits leaves as they are."""
    for _ in range(2):
        sigmas = ((sigmas * 1000).bfloat16() / 1000).bfloat16().float()
    return sigmas


@node("LATENT", shape="STRING", seed="INT")
def Latent(shape, seed):
    """Seed 0: an empty one."""
    shape = json.loads(shape)
    return {"samples": random(shape, seed) if seed else torch.zeros(shape)}


@node("IMAGE", width="INT", height="INT", frames="INT", seed="INT")
def Image(width, height, frames, seed):
    small = random((frames, 3, height // 32, width // 32), seed).sigmoid()
    return torch.nn.functional.interpolate(
        small, size=(height, width), mode="bilinear"
    ).movedim(1, -1)


class PoolingVAE:
    """Latents that are the pictures made small, each channel in its own way."""

    def __init__(self, channels, side, frames):
        self.channels, self.side, self.frames = channels, side, frames

    def spacial_compression_encode(self):
        return self.side

    def encode(self, pixels):
        logging.info("The tests' VAE encodes")
        small = torch.nn.functional.avg_pool2d(
            pixels[..., :3].movedim(-1, 1), self.side
        )
        mixed = torch.einsum(
            "nchw,cd->ndhw", small, random((3, self.channels), 5).to(small.device)
        )
        if not self.frames:
            return mixed
        count = max((len(pixels) - 5) // 17, 0) * 5 + 2 if len(pixels) > 1 else 1
        return mixed[:count].movedim(0, 1)[None]


@node("VAE", channels="INT", side="INT", frames="BOOLEAN")
def VAE(channels, side, frames):
    return PoolingVAE(channels, side, frames)


@node("MODEL", model="MODEL", how="STRING")
def Patch(model, how):
    """What packs of others do to a model."""
    model = model.clone()
    if how == "replaces a block and scales what it makes":

        def patch(given, extra):
            return {"img": extra["original_block"](given)["img"] * 0.9}

        for kind in ("single_block", "double_block"):
            model.set_model_patch_replace(patch, "dit", kind, 1)
    elif how.startswith(("gives a block other places", "turns the rows of a block")):

        def patch(given, extra):
            name = "pe" if "pe" in given else "rope_freqs"
            table = given[name]
            # Every row twice as far from the first, or by the rotations of other pairs.
            table = table @ table if how.startswith("gives") else table.flip(-3)
            return extra["original_block"]({**given, name: table})

        for kind in ("single_block", "double_block"):
            model.set_model_patch_replace(patch, "dit", kind, 1)
    elif how == "gives each block places of its own, and looks at the rows":

        def patch(given, extra, times):
            table = torch.linalg.matrix_power(given["pe"], times)
            return {"img": extra["original_block"]({**given, "pe": table})["img"] * 0.9}

        for index in range(4):
            some = functools.partial(patch, times=index + 2)
            model.set_model_patch_replace(some, "dit", "single_block", index)
    elif how == "puts a patch between the blocks as the model is called":

        def wrap(forward, *args, **kwargs):
            def between(options):
                return options | {
                    "patches": options.get("patches", {})
                    | {"single_block": [lambda given: {"img": given["img"] + 0.01}]}
                }

            known = model.model_options["transformer_options"].keys()
            args = [
                between(a) if isinstance(a, dict) and known <= a.keys() else a
                for a in args
            ]
            return forward(*args, **kwargs)

        model.add_wrapper(WrappersMP.DIFFUSION_MODEL, wrap)
    elif how == "gives all blocks other places":
        model.set_model_post_input_patch(
            lambda given: given | {"pe": given["pe"] @ given["pe"]}
        )
    elif how == "looks at every block":
        model.set_model_patch(
            lambda given: {"img": given["img"] + 0.01}, "single_block"
        )
        model.set_model_double_block_patch(lambda given: {"img": given["img"] + 0.01})
    elif how == "ends the rows of a ControlNet with the step":
        # As Z-Image's own last blocks do: the tests' has 2, and not 30.
        options = model.model_options["transformer_options"]

        def wrap(forward, *args, **kwargs):
            for patch in options["patches"]["double_block"]:
                patch.temp_data = None
            return forward(*args, **kwargs)

        model.add_wrapper(WrappersMP.DIFFUSION_MODEL, wrap)
    elif how == "changes the rows before the blocks":
        model.set_model_post_input_patch(lambda given: {"img": given["img"] * 0.9})
    elif how == "changes queries and keys":
        model.set_model_attn1_patch(
            lambda q, k, v, pe=None, attn_mask=None, extra_options=None: {
                "q": q,
                "k": k * 0.9,
            }
        )
    elif how == "replaces the attention":

        def override(function, *args, **kwargs):
            return function(*args, **kwargs) * 0.9

        model.model_options["transformer_options"]["optimized_attention_override"] = (
            override
        )
    elif how.startswith("hooks a layer"):
        layers = model.get_model_object("diffusion_model")
        block = next(
            getattr(layers, name)
            for name in ("transformer_blocks", "layers", "blocks")
            if hasattr(layers, name)
        )[0]

        def put(*_):
            block.held = block.register_forward_hook(
                lambda module, given, made: made * 0.9
            )

        def take(*_):
            block.held.remove()

        def in_the_run(forward, *args, **kwargs):
            block.calls = getattr(block, "calls", 0) + 1
            if block.calls == 2:
                put()
            return forward(*args, **kwargs)

        def after_the_run(*_):
            del block.calls
            take()

        if how.endswith("as a run begins"):
            model.add_callback(CallbacksMP.ON_PRE_RUN, put)
            model.add_callback(CallbacksMP.ON_CLEANUP, take)
        elif how.endswith("in the middle of a run"):
            model.add_wrapper(WrappersMP.DIFFUSION_MODEL, in_the_run)
            model.add_callback(CallbacksMP.ON_CLEANUP, after_the_run)
        else:
            model.set_injections("test", [PatcherInjection(inject=put, eject=take)])
    elif how.startswith("computes with code of its own"):
        layers = model.get_model_object("diffusion_model")
        blocks = layers.transformer_blocks
        kind, own = type(blocks[0]), type(blocks[0]).forward

        class Scaled(torch.nn.Module):
            def __init__(self, block):
                super().__init__()
                self.block = block

            def forward(self, *args, **kwargs):
                return self.block(*args, **kwargs) * 0.9

        def in_a_blocks_place(forward, *args, **kwargs):
            block = blocks[0]
            blocks[0] = Scaled(block)
            try:
                return forward(*args, **kwargs)
            finally:
                blocks[0] = block

        def in_all_blocks(forward, *args, **kwargs):
            kind.forward = lambda *a, **k: own(*a, **k) * 0.9
            try:
                return forward(*args, **kwargs)
            finally:
                kind.forward = own

        def in_all(apply, given):
            forward = type(layers).forward
            layers.forward = lambda *a, **k: type(layers)._forward(layers, *a, **k)
            try:
                return apply(given["input"], given["timestep"], **given["c"])
            finally:
                assert forward is type(layers).forward
                del layers.forward

        if how.endswith("the model"):
            model.set_model_unet_function_wrapper(in_all)
        else:
            wrapper = in_all_blocks if how.endswith("all blocks") else in_a_blocks_place
            model.add_wrapper(WrappersMP.DIFFUSION_MODEL, wrapper)
    else:
        raise ValueError(how)
    return model


@node("MODEL_PATCH", model_patch="MODEL_PATCH")
def Flawed(model_patch):
    """A ControlNet of Z-Image as ComfyUI marks version 2.0, which has 15 blocks and is too large for
    the tests: its refiners add nothing, and its other blocks run in their place too."""
    patch = model_patch.clone()
    patch.model = copy.copy(model_patch.model)
    patch.model.broken = True
    return patch


class Save:
    """A latent, whether it has a sound or not, or a prompt's states."""

    RETURN_TYPES, FUNCTION, CATEGORY, OUTPUT_NODE = (), "save", "tests", True

    @classmethod
    def INPUT_TYPES(cls):
        return {"optional": {"latent": ("LATENT",), "conditioning": ("CONDITIONING",)}}

    def save(self, latent=None, conditioning=None):
        if latent is None:
            streams = [states for states, _ in conditioning]
        else:
            samples = latent["samples"]
            streams = (
                samples.unbind() if getattr(samples, "is_nested", False) else [samples]
            )
        name = f"{uuid.uuid4().hex}.safetensors"
        tensors = {
            str(i): stream.float().cpu().contiguous().clone()
            for i, stream in enumerate(streams)
        }
        save_file(tensors, os.path.join(folder_paths.get_output_directory(), name))
        return {
            "ui": {"latents": [{"filename": name, "subfolder": "", "type": "output"}]}
        }


# In the place of the pack ComfyUI-GGUF, whose nodes ComfyUI loads after Splash's too.
_folders, _ = folder_paths.folder_names_and_paths["diffusion_models"]
folder_paths.folder_names_and_paths["unet_gguf"] = _folders, {".gguf"}


@node("MODEL", unet_name=folder_paths.get_filename_list("unet_gguf"))
def LoaderGGUF(unet_name):
    raise AssertionError("the pack loads a file that Splash knows")


NODE_CLASS_MAPPINGS = {"SplashTestSave": Save, "UnetLoaderGGUF": LoaderGGUF} | {
    f"SplashTest{kind.__name__}": kind
    for kind in (Conditioning, Values, Levels, Latent, Image, VAE, Patch, Flawed)
}
