"""A text encoder of ComfyUI's whose layers and vision tower Splash's engine computes.

ComfyUI's CLIP stays what it is: its tokenizer, the weights of words, embeddings, the
sizes of pictures, what is cut of the prompt, and hooks. The engine gets a picture's pixels
and gives what the tower makes of them, and gets the rows that go into the first layer and
gives the states after those layers that are wanted.
"""

import collections
import copy
import hashlib
import time
import weakref

import comfy.sd
import torch
from comfy.text_encoders.llama import Llama2_

from . import engine, gguf, words
from .families import by_name
from .later import Later
from .link import Link, NeedsComfyUI, opened
from .patcher import SplashPatcher, is_plain

# By what ComfyUI calls them.
ENCODERS = {
    "qwen3vl_8b": "Qwen3-VL 8B",
    "qwen3vl_32b": "Qwen3-VL 32B",
    "qwen3_4b": "Qwen3 4B",
}
KEPT = 1 << 28  # the bytes of pictures that are kept for the next prompts, at the most


def open_clip(path, kind, embeddings, node=None):
    """The CLIP of a text encoder's file: ComfyUI's own if Splash does not know it."""

    def load():
        return load_file(path, kind, embeddings)

    with words.told(node):
        clip, known = opened(load, lambda made: take_clip(made, path, node))
    if not known:
        words.not_known(node, clip.cond_stage_model, ENCODERS.values())
    return clip


def kind_of(name):
    """What a loader's `type` names, as ComfyUI's own has it."""
    kinds = comfy.sd.CLIPType
    return getattr(kinds, name.upper(), kinds.STABLE_DIFFUSION)


def load_file(path, kind, embeddings):
    """ComfyUI's CLIP of a file, of a GGUF too, which ComfyUI itself does not read."""
    if not gguf.is_gguf(path):
        return comfy.sd.load_clip([path], embeddings, kind, disable_dynamic=True)
    tensors = gguf.read(path)
    if "model.layers.0.self_attn.q_proj.weight" not in tensors:
        raise gguf.NotOurs(
            "this GGUF holds no text encoder that Splash can open. "
            "Take its safetensors file, or the loader of the pack ComfyUI-GGUF"
        )
    options = {"custom_operations": gguf.Operations}
    clip = comfy.sd.load_text_encoder_state_dicts(
        [tensors], embeddings, kind, options, disable_dynamic=True
    )
    # For who opens the file again.
    clip.patcher.cached_patcher_init = (
        lambda *given: load_file(*given).patcher,
        (path, kind, embeddings),
    )
    return clip


def take_clip(clip, path, node=None):
    """Has Splash compute a CLIP that ComfyUI has just loaded from this file, if it knows it."""
    name, layers = _known(clip)
    if layers is None or not is_plain(clip.patcher):
        return False
    model = clip.cond_stage_model
    # ComfyUI may count it as loaded already, where that takes nothing.
    model.model_lowvram = (
        True  # has ComfyUI take its marks away, as unpatch_model() does
    )
    clip.patcher.detach()
    model.splash = TextEncoder(model, name, layers, path, node)
    clip.patcher.__class__ = SplashPatcher
    return True


def title_of(clip):
    """What a CLIP is called that ComfyUI has loaded, or None if Splash does not know it."""
    name, layers = _known(clip)
    return layers and ENCODERS[name]


def _known(clip):
    """What ComfyUI calls its text encoder, and the module of its layers: None if it is another."""
    model = clip.cond_stage_model
    name = getattr(model, "clip", None)
    layers = getattr(
        getattr(getattr(model, str(name), None), "transformer", None), "model", None
    )
    known = name in ENCODERS and isinstance(layers, Llama2_)
    return name, layers if known else None


class TextEncoder(Link):
    def __init__(self, model, name, layers, path, node):
        super().__init__(model, f"{name}.transformer.", path, "text", node)
        self.title = ENCODERS[name]
        self.blocks = (f"{name}.transformer.model.layers.",)
        self.layers = weakref.ref(layers)
        layers.forward = self.forward
        # What the tower made of the last pictures, by a digest of their pixels, and those that the
        # prompt of the moment has shown so far.
        self.pictures, self.shown = collections.OrderedDict(), set()
        self.noticed = None  # why ComfyUI computed a picture, as the page was told last
        if tower := getattr(getattr(model, name).transformer, "visual", None):
            self.tower = weakref.ref(tower)
            tower.forward = self.see

    # Pictures.

    def see(self, patches, grid, **others):
        """In place of the vision tower's forward, for each picture of each prompt and each two frames
        of a video: the rows of its tokens, and what these gain after each of the first layers."""
        tower, patcher = self.tower(), self.patcher and self.patcher()
        one = grid.shape[0] == 1 and grid[0, 0] == 1
        if patcher and one and not (others or self.whole):
            try:
                weights = self.weights_of(patcher)
                if not weights.changes("visual."):
                    self.steadily(lambda: self.set_name(weights))
                    if seen := self._see(patches, grid, weights):
                        return seen
            except NeedsComfyUI:
                pass  # as forward() finds too, and says
            except engine.EngineError as error:
                patcher.let_comfyui(error)
        return type(tower).forward(tower, patches, grid, **others)

    def _see(self, patches, grid, weights):
        """None: the engine cannot compute this one, and says why in the log and once in the page."""
        frames = pixels_of(patches, grid)
        digest = hashlib.sha256(frames.numpy()).digest(), frames.shape
        if (rows := self.pictures.get(digest)) is None:
            shape, began = list(frames.shape[:3]), time.monotonic()

            def ask():
                self.say("Splash reads the picture")
                message = {"do": "see", "set": self.set_name(weights), "shape": shape}
                return self.ask(message, [frames])

            try:
                event, made = self.steadily(ask)
            except engine.EngineError as error:
                if not self.running:
                    raise
                node = self.node if str(error) != self.noticed else None
                words.notice(node, f"the pictures of {self.title}", str(error))
                self.noticed = str(error)
                return None
            # As the engine computes them: in 16 bits.
            rows = made.to(torch.bfloat16).view(event["shape"])
            self._keep(digest, rows)
            took = words.seconds(time.monotonic() - began)
            words.tell(self.node, f"Splash read the picture in {took}")
        else:
            self.pictures.move_to_end(digest)
        self.shown.add(digest)
        merged, *gains = rows.float().to(patches.device)
        return merged, gains

    def _keep(self, digest, rows):
        """For the next prompts. Others go where it does not fit, the oldest first, but none that this
        prompt has shown: of more pictures than fit each would go just before it comes again."""

        def fits():
            return sum(r.nbytes for r in (*self.pictures.values(), rows)) <= KEPT

        for old in [each for each in self.pictures if each not in self.shown]:
            if fits():
                break
            del self.pictures[old]
        if fits() or not self.pictures:
            self.pictures[digest] = rows

    def shrink(self, count):
        """The pictures go first, and of these the oldest."""
        freed = 0
        while self.pictures and freed < count:
            freed += self.pictures.popitem(last=False)[1].nbytes
        return freed + super().shrink(count - freed) if freed < count else freed

    def release(self):
        self.pictures.clear()
        super().release()

    # Text.

    def weights_of(self, patcher):
        """The weight set of the moment, once the engine is there, which says what LoRAs it takes."""
        if reason := patcher.only_comfyui():
            raise NeedsComfyUI(reason)
        self.steadily(lambda: None)
        return patcher.weight_set()

    def only_comfyui(self, call):
        mask = call["attention_mask"]
        if mask is not None and not mask.bool().all():
            return "prompts of different lengths are filled up in one batch"
        for name in ("past_key_values", "freqs_cis", "decode_buffers"):
            if call.get(name) is not None:
                return "it writes text"
        return None

    def forward(self, *args, **kwargs):
        module, patcher = self.layers(), self.patcher and self.patcher()

        def comfyui():
            return type(module).forward(module, *args, **kwargs)

        self.shown = set()
        if patcher and not self.whole:
            call = by_name(type(module).forward, module, args, kwargs)
            try:
                if reason := self.only_comfyui(call):
                    raise NeedsComfyUI(reason, lasts=False)
                weights = self.weights_of(patcher)
                return self._later(module, patcher, weights, comfyui, call)
            except (NeedsComfyUI, engine.EngineError) as needs:
                patcher.let_comfyui(needs)
        return comfyui()

    def _later(self, module, patcher, weights, comfyui, call):
        """What forward() gives, computed once somebody looks at it. The patches and hooks are those
        of now, whatever becomes of them until then."""
        rows, positions = call["embeds"], call["position_ids"]
        if rows is None:
            rows = module.embed_tokens(call["x"], out_dtype=call["dtype"])
        count = len(module.layers)
        places = torch.arange(rows.shape[1]) if positions is None else positions
        places = places.view(-1, rows.shape[1]).expand(3, -1).T
        shown = call.get("visual_pos_masks"), call.get("deepstack_embeds")
        norm = copy.copy(module.norm)
        if norm is not None:
            norm._parameters = dict(norm._parameters)

        def normed(states):
            return states if norm is None else norm(states)

        def after(layers):
            """The states after so many layers, [batch][of these][token][value]."""
            made = [
                self.steadily(
                    lambda one=one: self._encode(one, places, shown, layers, weights)
                )
                for one in rows
            ]
            return torch.stack(made)

        def later(output, shape, make):
            like = torch.empty(shape, dtype=torch.float32, device="meta")
            return Later(
                like,
                rows.device,
                lambda: self._read(patcher, make, lambda: comfyui()[output]),
            )

        last = later(0, rows.shape, lambda: normed(after([count])[:, 0]))
        wanted = call["intermediate_output"]
        if wanted is None:
            return last, None
        one = not isinstance(wanted, (list, str))
        if one:
            layers = [wanted % count + 1]
        else:
            layers = range(count + 1) if wanted == "all" else sorted(set(wanted))

        def between():
            states = after(layers)
            if wanted == "all":
                states = torch.cat([states[:, :-1], normed(states[:, -1:])], dim=1)
            if call["final_layer_norm_intermediate"]:
                states = normed(states)
            return states[:, 0] if one else states

        batch, *each = rows.shape
        return last, later(1, [batch, *([] if one else [len(layers)]), *each], between)

    def _read(self, patcher, make, comfyui):
        """States that somebody looks at, maybe long after the prompt was encoded: where ComfyUI has
        let go of the text encoder since, it is let go of again."""
        gone, began = not self.running, time.monotonic()
        self.run += 1
        try:
            made = make()
            took = words.seconds(time.monotonic() - began)
            words.tell(self.node, f"Splash computed the prompt in {took}")
            return made.to(torch.float32)
        except engine.EngineError as needs:
            patcher.let_comfyui(needs)
            return comfyui().to(torch.float32)
        finally:
            if gone:
                patcher.detach()

    def _encode(self, rows, places, shown, layers, weights):
        layers, (mask, features) = list(layers), shown
        message = {
            "do": "encode",
            "set": self.set_name(weights),
            "rows": list(rows.shape),
            "layers": layers,
        }
        tensors = [rows, places]
        if features is not None:
            # What the vision tower adds to the pictures' rows after each of the first layers.
            message["shown"] = mask[0].nonzero()[:, 0].tolist()
            tensors += features
            message["features"] = len(features)
        _, states = self.ask(message, tensors)
        return states.view(len(layers), *rows.shape).to(rows.device)


def pixels_of(patches, grid):
    """The two frames that a tower's patches are cut of, [frame][row][column][color] in bytes, as the
    engine's tower takes them."""
    _, down, across = grid[0].tolist()
    cut = patches.reshape(down // 2, across // 2, 2, 2, 3, 2, 16, 16)
    frames = cut.permute(5, 0, 2, 6, 1, 3, 7, 4).reshape(2, 16 * down, 16 * across, 3)
    return (frames * 127.5 + 127.5).round().clamp(0, 255).to("cpu", torch.uint8)
