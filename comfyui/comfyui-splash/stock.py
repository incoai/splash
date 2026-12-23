"""ComfyUI's own loader nodes with Splash behind them, where Splash opened ComfyUI, and those that
load GGUF files, of the pack ComfyUI-GGUF, if it is there.

A workflow that loads its models by them needs no change then. Each loads as it always
does, and Splash takes what it knows of that. A user who sets one of a loader's options
asks ComfyUI for something of its own, such as fp8 weights or the CPU, and has it, and is told
that this is slower.
"""

import logging

import folder_paths
import nodes

from . import gguf, model, pixels, text, words
from .link import opened

# What has Splash take what a loader loaded, and what that is called if Splash knows it.
_MODEL = model.take_model, model.title_of
_CLIP = text.take_clip, text.title_of
_VAE = pixels.take_vae, pixels.title_of
# By the loader's name: the input that names its file, the folder of these files, and these two.
_LOADERS = {
    "UNETLoader": ("unet_name", "diffusion_models", *_MODEL),
    "CLIPLoader": ("clip_name", "text_encoders", *_CLIP),
    "VAELoader": ("vae_name", "vae", *_VAE),
}


def _read_model(path, inputs):
    return model.load_file(path)


def _read_clip(path, inputs):
    embeddings = folder_paths.get_folder_paths("embeddings")
    return text.load_file(path, text.kind_of(inputs["type"]), embeddings)


# The same of that pack's, and what opens the files in their place, as Splash's own nodes do.
_GGUF_LOADERS = {
    "UnetLoaderGGUF": ("unet_name", "unet_gguf", *_MODEL, _read_model),
    "UnetLoaderGGUFAdvanced": ("unet_name", "unet_gguf", *_MODEL, _read_model),
    "CLIPLoaderGGUF": ("clip_name", "clip_gguf", *_CLIP, _read_clip),
}
# What is no option but says what the file is.
_KIND = "type"


def replace_loaders():
    """The nodes alone: other code that uses their classes, or calls them itself, gets
    what was there."""
    for name, about in _LOADERS.items():
        loader = nodes.NODE_CLASS_MAPPINGS[name]
        if issubclass(loader, getattr(nodes, name)):  # ComfyUI's, or one built on it
            nodes.NODE_CLASS_MAPPINGS[name] = _with_splash(loader, *about)
        else:
            pack = words.pack_of(loader) or "another pack"
            logging.warning(
                "%s is a node of %s here, which Splash leaves as it is", name, pack
            )


def replace_gguf_loaders(prompt):
    """The same of the pack for GGUF, before each prompt, as the pack may load after this one."""
    for name, about in _GGUF_LOADERS.items():
        loader = nodes.NODE_CLASS_MAPPINGS.get(name)
        if loader and not hasattr(loader, "of_splash"):
            nodes.NODE_CLASS_MAPPINGS[name] = _with_splash(loader, *about)
    return prompt


def _with_splash(loader, file, folder, take, title_of, reads=None):
    """`reads`: what opens a file in the loader's place, unless Splash does not know the model."""

    class Loader(loader):
        FUNCTION = "load"
        of_splash = True

        @classmethod
        def INPUT_TYPES(cls):
            # Under the node with this id is said who computes.
            taken = super().INPUT_TYPES()
            hidden = taken.get("hidden", {}) | {"splash_node": "UNIQUE_ID"}
            return taken | {"hidden": hidden}

        def load(self, splash_node=None, **inputs):
            def plain():
                return getattr(super(Loader, self), loader.FUNCTION)(**inputs)

            path = folder_paths.get_full_path(folder, inputs[file])
            if splash_node is None or not path:  # called by a node, or no file at all
                return plain()
            if option := _option(super().INPUT_TYPES(), inputs, file):
                made = plain()
                if title := title_of(made[0]):
                    words.warn(splash_node, title, words.of_option(*option))
                else:
                    words.show(splash_node, words.in_short(words.UNKNOWN))
                return made
            by = (lambda: (reads(path, inputs),)) if reads else plain
            why = words.UNKNOWN
            try:
                made, known = opened(by, lambda made: take(made[0], path, splash_node))
            except gguf.Unreadable as error:
                known, why = False, str(error)
                if not isinstance(error, gguf.NotOurs):
                    words.toast(splash_node, why)
            if not known:
                words.show(splash_node, words.in_short(why))
            return plain() if reads and not known else made

    return Loader


def _option(taken, inputs, file):
    """An option of the loader that is set to something else than it is by itself, if one is: its
    name, what it is set to, and what it is by itself."""
    for name, (kind, *more) in (taken["required"] | taken.get("optional", {})).items():
        about = {"default": kind[0]} if isinstance(kind, list) else {}
        about |= more[0] if more else {}
        if name in (file, _KIND) or name not in inputs or "default" not in about:
            continue
        if inputs[name] != about["default"]:
            return name, inputs[name], about["default"]
    return None
