"""A VAE of ComfyUI's that Splash's engine computes.

ComfyUI's VAE stays what it is, with its batches, tiles, crops and formats. The engine
turns a latent into pixels and pixels into a latent, both as the VAE's own model has them.
"""

import time
import weakref

import comfy.ldm.minimax.audio_vae
import comfy.ldm.minimax.vae
import nodes
import torch
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from comfy.ldm.models.autoencoder import AutoencodingEngine
from comfy.ldm.wan.vae2_2 import WanVAE

from . import engine, words
from .link import Link, NeedsComfyUI, opened
from .patcher import SplashPatcher, is_plain

KNOWN = ("Qwen-Image-2.1's", "FLUX.1's", "FLUX.2's", "MiniMax-H3's")


def open_vae(name, path, node=None):
    """The VAE of a file: ComfyUI's own if Splash does not know it. No path: one of ComfyUI's own
    small ones for previews, or none at all."""

    def take(made):
        return path is not None and take_vae(made[0], path, node)

    (vae,), known = opened(lambda: nodes.VAELoader().load_vae(name), take)
    if path is not None and not known:
        words.not_known(node, vae.first_stage_model, KNOWN)
    return vae


def take_vae(vae, path, node=None):
    """Has Splash compute a VAE that ComfyUI has just loaded from this file, if it knows it."""
    if not is_known(vae) or not is_plain(vae.patcher):
        return False
    vae.patcher.detach()
    vae.first_stage_model.splash = PixelCoder(vae, path, node)
    vae.patcher.__class__ = SplashPatcher
    return True


def title_of(vae):
    """What a VAE is called that ComfyUI has loaded, or None if Splash does not know it."""
    return PixelCoder.title if is_known(vae) else None


def is_known(vae):
    model, channels = vae.first_stage_model, vae.latent_channels
    if isinstance(model, WanVAE):
        return channels == 64  # Qwen's; the others are of videos
    if isinstance(model, AutoencodingEngine):
        first = getattr(model.decoder, "conv_in", None)
        # FLUX.1's, which Z-Image has too, and FLUX.2's, which Ideogram has.
        return isinstance(first, torch.nn.Conv2d) and channels in (16, 128)
    minimax = comfy.ldm.minimax.vae, comfy.ldm.minimax.audio_vae
    return type(model).__module__ in [module.__name__ for module in minimax]


class PixelCoder(Link):
    title = "this VAE"

    def __init__(self, vae, path, node):
        model = vae.first_stage_model
        super().__init__(model, "", path, "pixels", node)
        # Values reach the engine as they are, and ComfyUI's code in its own type.
        self.vae, self.own_type = weakref.ref(vae), vae.vae_dtype
        vae.vae_dtype = torch.float32
        model.decode = lambda *a, link=weakref.ref(self), **k: link().turn(
            "decode", *a, **k
        )
        model.encode = lambda *a, link=weakref.ref(self), **k: link().turn(
            "encode", *a, **k
        )

    def computes(self, reason, run=True):
        super().computes(reason, run)
        if vae := self.vae():
            vae.vae_dtype = self.own_type

    def put_back(self):
        super().put_back()
        if vae := self.vae():
            vae.vae_dtype = torch.float32

    def only_comfyui(self, way, values, options):
        if options:
            return f"it is asked for `{next(iter(options))}`"
        # A video's decoder that was trained to make a still of one latent frame.
        model = self.model()
        still = type(model) is MiniMaxH3VideoVAE and model.still_frame is not None
        if still and way == "decode" and values.shape[2] == 1:
            return "its file decodes one frame in a way of its own"
        return None

    def turn(self, way, values, output_buffer=None, device=None, **options):
        model, patcher = self.model(), self.patcher and self.patcher()
        more = {} if output_buffer is None else {"output_buffer": output_buffer}
        if device is not None:
            more["device"] = device
        if patcher and not self.whole:
            self.run += 1
            began = time.monotonic()
            try:
                if reason := patcher.only_comfyui():
                    raise NeedsComfyUI(reason)
                if reason := self.only_comfyui(way, values, options):
                    raise NeedsComfyUI(reason, lasts=False)
                made = torch.stack(
                    [
                        self.steadily(lambda one=one: self._turn(way, one))
                        for one in values
                    ]
                )
                took = words.seconds(time.monotonic() - began)
                words.tell(self.node, f"Splash {way}d in {took}")
                return made if output_buffer is None else output_buffer.copy_(made)
            except (NeedsComfyUI, engine.EngineError) as needs:
                patcher.let_comfyui(needs)
                values = values.to(patcher.load_device)
        return getattr(type(model), way)(
            model, values.to(self.own_type), **more, **options
        )

    def _turn(self, way, values):
        message = {
            "do": way,
            "set": self.set_name(self.patcher().weight_set()),
            "shape": list(values.shape),
        }
        event, made = self.ask(message, [values])
        return made.view(event["shape"]).to(values.device)
