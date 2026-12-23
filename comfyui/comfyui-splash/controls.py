"""The Fun ControlNets of these models, whose blocks Splash's engine computes among the model's.

ComfyUI's nodes put them on a MODEL as patches between its blocks. One that is alone there,
or with others of its kind, the engine takes whole: its file, its strength, the blocks of the
model that its own follow, and the latent that it goes by, as the node has made it of its
pictures and masks. It is the same through all steps and seeds of a node, so it is made once.

What this does not know, as a patch of another shape in a ComfyUI to come, stays a patch.
"""

import contextlib
import weakref
from dataclasses import dataclass

import folder_paths
import nodes
import safetensors
import torch
from comfy.ldm.common_dit import pad_to_patch_size
from comfy.ldm.minimax.model import patchify_video


@dataclass
class Control:
    """`rows`: what the ControlNet's input layer takes for each row of the output's picture or
    video, [of a batch][row][value]; `after`: the model's blocks that its own follow."""

    path: str
    strength: float
    after: list
    rows: torch.Tensor


class Kind:
    """`patch`: the name of ComfyUI's class of its patches; `made`: the members in which one keeps
    what it has made of its pictures, which goes at the end of a run."""

    patch = ""
    made = ()

    def part(self, options):
        """The patches of this kind, in order, and the options without them."""
        raise NotImplementedError

    def works(self, patch, options):
        """Whether it has something to do in this step."""
        raise NotImplementedError

    def flaw(self, patch):
        """Why the engine does not take its file, in words, if ComfyUI knows of something."""
        return None

    def after(self, patch, blocks):
        """Which of the model's `blocks` the ControlNet's follow."""
        raise NotImplementedError

    def rows(self, patch, call, model):
        raise NotImplementedError


class OfBlocks(Kind):
    """One that replaces blocks, each patch around the one that was there before."""

    block = ""  # the name of the class of the patch of a block

    def part(self, options):
        found, left, replaced = [], {}, options.get("patches_replace", {})
        for place, patch in replaced.get("dit", {}).items():
            chain = []
            while type(patch).__name__ == self.block:
                chain.insert(0, patch.control_patch)
                patch = patch.previous
            found += [p for p in chain if not any(p is f for f in found)]
            if patch is not None:
                left[place] = patch
        return found, options | {"patches_replace": replaced | {"dit": left}}

    def works(self, patch, options):
        return patch.active


class QwenImage21(OfBlocks):
    patch, block = "QwenImage21FunControlPatch", "QwenImage21FunControlBlockPatch"
    made = ("control",)

    def after(self, patch, blocks):
        return list(patch.injection_layers)

    def rows(self, patch, call, model):
        return patch.control.flatten(2).transpose(1, 2)


class MiniMaxH3(OfBlocks):
    patch, block = "MiniMaxH3FunControlPatch", "MiniMaxH3FunControlBlockPatch"
    made = "control_latent", "control_latent_shape"

    def after(self, patch, blocks):
        return list(patch.model_patch.model.injection_layers)

    def rows(self, patch, call, model):
        net = patch.model_patch.model
        latent = pad_to_patch_size(
            patch.control_latent.to(torch.float32), net.patch_size
        )
        rows = patchify_video(latent, net.patch_size)
        width = net.control_in_dim * torch.Size(net.patch_size).numel()
        return torch.nn.functional.pad(rows, (0, width - rows.shape[1]))[None]


class ZImage(Kind):
    patch = "ZImageControlPatch"

    def part(self, options):
        found, patches = [], dict(options.get("patches", {}))
        for name in ("noise_refiner", "double_block"):
            mine = [p for p in patches.get(name, ()) if type(p).__name__ == self.patch]
            found += [p for p in mine if not any(p is f for f in found)]
            patches[name] = [p for p in patches.get(name, ()) if p not in mine]
        return found, options | {"patches": patches}

    def works(self, patch, options):
        first, last = patch.sigma_range
        return last <= float(options["sigmas"].flatten()[0]) <= first

    def flaw(self, patch):
        if getattr(patch.model_patch.model, "broken", False):
            return "its refiners add nothing. Take version 2.1 of it"
        return None

    def after(self, patch, blocks):
        net = patch.model_patch.model
        apart = round(30 / net.n_control_layers)
        return [i * apart for i in range(net.n_control_layers) if i * apart < blocks]

    def rows(self, patch, call, model):
        # It makes its latent as it is called, here for a block that has none of its own after it.
        x = pad_to_patch_size(call["x"], (model.patch_size, model.patch_size))
        options = call["transformer_options"]
        patch(
            {
                "x": x,
                "img": None,
                "txt": None,
                "transformer_options": options,
                "block_index": 1 << 20,
            }
        )
        image, p = patch.encoded_image, model.patch_size
        count, channels, height, width = image.shape
        places = image.view(count, channels, height // p, p, width // p, p)
        return places.permute(0, 2, 4, 3, 5, 1).flatten(3).flatten(1, 2)


def of_call(kind, patches, call, model, blocks):
    """What the engine is to compute of these ControlNets in a call. None where ComfyUI has them in
    a form that is not known here."""
    try:
        return [
            Control(
                file_of(patch.model_patch),
                float(patch.strength),
                kind.after(patch, blocks),
                kind.rows(patch, call, model),
            )
            for patch in patches
        ]
    except (AttributeError, KeyError, TypeError):
        return None


def of_model(kind, options):
    """The patches of ControlNets among a MODEL's options, and these without them."""
    if kind is None:
        return [], options
    try:
        return kind.part(options)
    except (AttributeError, KeyError, TypeError):
        return [], options


def at_work(kind, options):
    """Those of them that have something to do in a step, and the options without any."""
    patches, rest = of_model(kind, options)
    with contextlib.suppress(AttributeError, KeyError, TypeError):
        patches = [patch for patch in patches if kind.works(patch, options)]
    return patches, rest


@contextlib.contextmanager
def keeping(kind, options):
    """Has ComfyUI's cleaning up leave what the patches have made of their pictures, which another
    seed takes as it is."""
    patches, _ = of_model(kind, options)
    made = [(p, {name: getattr(p, name, None) for name in kind.made}) for p in patches]
    yield
    for patch, values in made:
        vars(patch).update(values)


_files = weakref.WeakKeyDictionary()  # by module: the file that it was loaded from
_copies = (
    weakref.WeakSet()
)  # the modules whose weights are not those of the mapped file yet


def know_files():
    """Has ComfyUI's loader of ControlNets note here which file each is of, as a MODEL_PATCH does not
    say and other files may be much like it. The node stays what it is, and other code that uses
    its class gets what was there."""
    loader = nodes.NODE_CLASS_MAPPINGS.get("ModelPatchLoader")
    if not hasattr(loader, "load_model_patch"):
        return

    class Loader(loader):
        def load_model_patch(self, name):
            made = super().load_model_patch(name)
            path = folder_paths.get_full_path("model_patches", name)
            if path and path.endswith(".safetensors"):
                _files[made[0].model] = path
                _copies.add(made[0].model)
            return made

    nodes.NODE_CLASS_MAPPINGS["ModelPatchLoader"] = Loader


def file_of(patcher):
    """The file that a ControlNet was loaded from. None: that is not known, or nodes have changed its
    weights."""
    if patcher.patches or patcher.model not in _files:
        return None
    path = _files[patcher.model]
    if patcher.model in _copies:
        _copies.remove(patcher.model)
        _map(patcher.model, path)
    return path


def _map(module, path):
    """Has a module take its weights from the mapped file, in place of a copy of them in memory."""
    own = dict(module.named_parameters())
    with safetensors.safe_open(path, "pt") as file:
        for name in own.keys() & set(file.keys()):
            mine, stored = own[name], file.get_tensor(name)
            plain = type(mine.data) is torch.Tensor and mine.device.type == "cpu"
            if plain and (mine.dtype, mine.shape) == (stored.dtype, stored.shape):
                mine.data = stored
