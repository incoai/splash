"""The rows between a denoiser's blocks: what stands in a block's place while ComfyUI's own forward
runs, and what the patches of nodes do there or inside the blocks."""

import inspect

import comfy.model_management
import comfy.quant_ops
import torch

from . import words
from .later import Later
from .link import NeedsComfyUI


class Block:
    """In place of a block's forward: its rows, computed with those of the blocks after it once
    somebody looks at them."""

    def __init__(self, run, names, index, where):
        self.run, self.names, self.index, self.where = run, names, index, where

    def __call__(self, rows, *_, attention=None, **__):
        if attention is not None:
            raise NeedsComfyUI("a node replaces a block's attention")
        first, start, places = self.index, rows, self.where.now
        if isinstance(rows, Later) and not rows.made and getattr(rows, "run", None):
            names, before, end, there, begun = rows.run
            if names == self.names and end == self.index and there is places:
                first, start = before, begun
        like = torch.empty(rows.shape, dtype=rows.dtype, device="meta")
        made = Later(
            like,
            rows.device,
            lambda: self.run(start, self.names, first, self.index + 1, places),
        )
        made.run = self.names, first, self.index + 1, places, start
        return made


# The places between the blocks where ComfyUI's models call the patches of nodes.
BETWEEN = "post_input", "single_block", "noise_refiner", "double_block"


def between(options):
    """Whether a node has something to do between the blocks."""
    patches, replaced = (
        options.get("patches", {}),
        options.get("patches_replace", {}).get("dit"),
    )
    return bool(replaced) or any(patches.get(name) for name in BETWEEN)


def inside(options):
    """What a node changes inside the blocks, if anything."""
    if patches := options.get("patches", {}).get("attn1_patch"):
        return words.of_node(
            "changes the queries, keys and values of its attention", patches[0]
        )
    if options.get("seamless_tiling"):
        return words.of_node("has it make tiling pictures")
    override = options.get("optimized_attention_override")
    if replaces_attention(override):
        return words.of_node("replaces its attention", override)
    return None


def replaces_attention(override):
    if override is None:
        return False
    # The choice of one of ComfyUI's own dense attentions, which are all the same but for rounding.
    if getattr(override, "__qualname__", "").startswith(
        "ModelPatcher.set_model_optimized_attention."
    ):
        return False
    # ComfyUI's sparse attention has kernels for some GPUs, and does what was there before on others.
    if getattr(override, "__qualname__", "").startswith("make_attention_override."):
        if comfy.quant_ops.ck.sol_attn_is_available(
            comfy.model_management.get_torch_device()
        ):
            return True
        return replaces_attention(
            inspect.getclosurevars(override).nonlocals.get("previous")
        )
    return True


def watched(options, where, table):
    """The options with each patch told when it changes more than a block's rows and their places,
    as the engine knows the rest by itself. `table`: the name of the rotations that say these."""
    options = dict(options)
    replaced = options.get("patches_replace", {})
    if replaced.get("dit"):
        dit = {
            place: _watch_block(patch, where, table)
            for place, patch in replaced["dit"].items()
        }
        options["patches_replace"] = replaced | {"dit": dit}
    if options.get("patches", {}).get("post_input"):
        patches = options["patches"]
        options["patches"] = patches | {
            "post_input": [_watch_input(p, where) for p in patches["post_input"]]
        }
    return options


def _watch_block(patch, where, table):
    known = "img", "transformer_options", "attention"

    def watch(given, extra):
        def original(changed):
            with where.back():
                for name, value in changed.items():
                    if name in known or value is given.get(name):
                        continue
                    if name != table or not where.move(value, given[name]):
                        raise NeedsComfyUI(f"a node changes the `{name}` of its blocks")
                if reason := inside(changed.get("transformer_options", {})):
                    raise NeedsComfyUI(reason)
                return extra["original_block"](changed)

        return patch(given, {**extra, "original_block": original})

    return watch


def _watch_input(patch, where):
    def watch(given):
        shape, table = given["img"].shape, given["pe"]
        made = patch(given)
        if made["img"].shape != shape or not where.move(made.get("pe", table), table):
            raise NeedsComfyUI("a node gives it other rows")
        return made

    return watch


def as_type(values, kind):
    """Every tensor of fractions in lists and tuples, and by name but in a dictionary's own, in the
    type that ComfyUI's model computes in, as its caller gives them to it."""

    def change(value, name=None):
        if torch.is_tensor(value):
            return (
                value.to(kind)
                if value.is_floating_point() and name not in ("timestep", "timesteps")
                else value
            )
        if isinstance(value, (list, tuple)):
            return type(value)(change(v) for v in value)
        return value

    args, kwargs = values
    # The noise level is the second argument of each of them.
    args = tuple(a if i == 1 else change(a) for i, a in enumerate(args))
    return args, {name: change(value, name) for name, value in kwargs.items()}
