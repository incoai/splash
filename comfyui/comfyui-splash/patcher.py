"""ComfyUI's ModelPatcher of a model that Splash's engine computes: which weights ComfyUI loads and
when, what nodes have changed, and what of that only ComfyUI can compute."""

import contextlib
import copy
import inspect
import logging
import weakref

import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.quant_ops
import comfy.utils
import torch

from . import controls, engine, gguf, words
from .between import Block, inside
from .link import NeedsComfyUI
from .weights import WeightSet, low_rank


def is_plain(patcher):
    """Whether ComfyUI loads its weights in the way that SplashPatcher goes on from."""
    return type(patcher) is comfy.model_patcher.ModelPatcher


BYPASS = "bypass_lora"  # what ComfyUI calls the injections of its bypass nodes


_WANTED = "its weights themselves are wanted"


class _Unpacked(comfy.model_patcher.LazyCastingParam):
    """A packed weight of a model that is saved, made as the file is written."""

    def __new__(cls, patcher, key, weight):
        like = torch.empty(weight.shape, dtype=torch.bfloat16, device="meta")
        return super().__new__(cls, patcher, key, like)

    def to(self, *args, **kwargs):
        weight = self.model.patch_weight_to_device(
            self.key, device_to=self.model.load_device, return_weight=True
        )
        if gguf.is_packed(weight):
            weight = weight.dequantize()
        return weight.to("cpu", torch.bfloat16)


class SplashPatcher(comfy.model_patcher.ModelPatcher):
    """ComfyUI's ModelPatcher of a model whose link is `model.splash`: it leaves the weights in
    their file while the engine computes, and gives the engine what nodes change in them."""

    needs_comfyui = None  # why, once a run of this very MODEL has shown it
    stay_packed = False  # while ComfyUI loads a model to compute with it

    @property
    def link(self):
        return self.model.splash

    def clone(self, *args, **kwargs):
        clone = super().clone(*args, **kwargs)
        if not hasattr(clone.model, "splash"):
            # ComfyUI has opened the file anew, as training does, and wants the model to itself.
            clone.__class__ = comfy.model_patcher.ModelPatcher
        return clone

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        # Those that one node adds are one LoRA.
        call = object()
        for patch in patches.values():
            if hasattr(patch, "weights") and not hasattr(patch, "splash_call"):
                with contextlib.suppress(AttributeError):
                    patch.splash_call = call
        return super().add_patches(patches, strength_patch, strength_model)

    def only_comfyui(self):
        """What about the MODEL itself keeps the engine from computing it, if anything does."""
        module = getattr(self.model, "diffusion_model", self.model)
        if self.needs_comfyui:
            return self.needs_comfyui
        if any(
            f"{name}.".startswith(self.link.weights.prefix)
            and not name.endswith("comfy_attention")
            for name in self.object_patches
        ):
            return words.of_node("replaces a part of it")
        into = "puts code of its own into its layers"
        if self.beside_layers() is None:
            return f"a node {into}. Load the LoRA by ComfyUI's plain LoRA node, and Splash computes it"
        others = [found for name, found in self.injections.items() if name != BYPASS]
        if any(others) or self.weight_wrapper_patches:
            return words.of_node(into)
        for part in module.modules():
            if code := self._foreign(part):
                return words.of_node(into, code)
        return inside(self.model_options["transformer_options"])

    def _foreign(self, part):
        """What runs in a module that is not ComfyUI's own code for it, if anything does."""
        for hook in *part._forward_pre_hooks.values(), *part._forward_hooks.values():
            return hook
        if "_orig_mod" in part._modules:
            return None  # what is in it, compiled
        code, forward = type(part).forward, part.__dict__.get("forward")
        # ComfyUI's hooks leave a module's own one there as they go.
        if forward and getattr(forward, "__func__", None) is not code:
            owner = getattr(forward, "__self__", None)
            known = isinstance(forward, Block) or owner is self.link
            return None if known or owner in self.link.hooks else forward
        known = words.module_of(code).partition(".")[0] in ("comfy", "torch")
        return None if known and part in self.link.parts else code

    def _bypasses(self):
        """The hooks by which ComfyUI's bypass nodes compute a LoRA beside a layer and not in its
        weight; None for what is no such hook."""
        for injection in self.injections.get(BYPASS, ()):
            made = inspect.getclosurevars(injection.inject).nonlocals.get("self")
            yield from getattr(made, "hooks", (None,))

    def beside_layers(self):
        """These LoRAs as patches of the layers' weights: the engine has every LoRA beside. None: one
        is of a kind that comes to something else so."""
        found = {}
        for hook in self._bypasses():
            if not hook or not (name := self.link.parts.get(hook.module)):
                return None
            adapter = self.link.adapters.setdefault(
                hook.adapter, copy.copy(hook.adapter)
            )
            patch = hook.multiplier, adapter, 1.0, None, None
            if not low_rank(patch):
                return None
            found.setdefault(f"{name}.weight", []).append(patch)
        return found

    def inject_model(self):
        """While the engine computes, its blocks need no hooks, and the layers around them do: ComfyUI
        runs these where a node works between the blocks, and for a text encoder always."""
        beside = self.beside_layers()
        if beside:
            self.link.hooks.update(self._bypasses())
        if self.link.whole or not beside:
            return super().inject_model()
        if self.is_injected or self.skip_injection:
            return
        for hook in self._bypasses():
            if not self.link.parts[hook.module].startswith(self.link.blocks):
                hook.inject()
        self.is_injected = True

    def weight_set(self):
        """What the engine is to compute with: the patches, and those of the hooks of the moment."""
        beside = tuple(map(id, self.injections.get(BYPASS, ())))
        key = self.patches_uuid, hooks_key(self.current_hooks), beside
        known = self.__dict__.setdefault("splash_sets", {})
        if key not in known:
            if len(known) == 8:
                del known[next(iter(known))]
            patches = {name: list(found) for name, found in self.patches.items()}
            hooked = self.get_combined_hook_patches(self.current_hooks)
            for more in hooked, self.beside_layers():
                for name, found in more.items():
                    patches.setdefault(name, []).extend(found)
            weights = self.link.weights
            made = weights.set_of(patches, self) if patches else WeightSet()
            # ComfyUI makes numbers of what is not a plain LoRA's.
            for name in (name for source in made.replaced for name in source.tensors):
                stored = weights.stored.get(weights.prefix + name)
                if gguf.only_the_engine_reads(stored):
                    does = "changes its weights otherwise than a LoRA does"
                    raise NeedsComfyUI(words.of_node(does))
            known[key] = made
        return known[key]

    # Loading.

    def model_patches_models(self):
        """What ComfyUI loads beside the model: not the weights of what the engine computes."""
        models = super().model_patches_models()
        if not models or self.link.whole or self.only_comfyui():
            return models
        ours = self.link.takes(self.model_options["transformer_options"])
        left = [m for m in models if any(m is net for net in ours)]
        self.link.left += [m for m in left if m not in self.link.left]
        return [m for m in models if m not in left]

    def load_the_left(self):
        """Once ComfyUI computes with it after all."""
        left, self.link.left = self.link.left, []
        if left:
            self._make_room(sum(m.model_size() for m in left))
            comfy.model_management.load_models_gpu(left)

    def _make_room(self, count):
        """Has ComfyUI let go of what this run does not need."""
        others = [
            m
            for m in comfy.model_management.current_loaded_models
            if m.model is self or m.currently_used
        ]
        comfy.model_management.free_memory(
            1.1 * count, self.load_device, keep_loaded=others
        )

    def load(
        self,
        device_to=None,
        lowvram_model_memory=0,
        force_patch_weights=False,
        full_load=False,
    ):
        reason = self.link.whole or self.only_comfyui()
        if reason or force_patch_weights:
            if not self.link.whole:
                self.link.computes(reason or _WANTED, run=bool(reason))
            self.stay_packed = not force_patch_weights
            try:
                super().load(
                    device_to, lowvram_model_memory, force_patch_weights, full_load
                )
            finally:
                self.stay_packed = False
            return self._patch_late()
        # Everything stays where it is, ready to be used from there with its patches. The engine
        # starts with the first run, as a node may want a model for its weights alone.
        with quiet():
            super().load(device_to, lowvram_model_memory=1)
        self._load_the_rest(device_to)

    def patch_weight_to_device(self, key, *args, return_weight=False, **kwargs):
        if self.stay_packed and not return_weight and self._stays_packed(key):
            return None
        return super().patch_weight_to_device(
            key, *args, return_weight=return_weight, **kwargs
        )

    def _stays_packed(self, key):
        """Whether a weight is a GGUF's packed one and its patches leave it its shape."""
        if key not in self.patches:
            return False
        weight, *_ = self.hook_backup.get(key) or (
            comfy.utils.get_attr(self.model, key),
        )
        shape = comfy.lora.calculate_shape(self.patches[key], weight, key)
        return gguf.is_packed(weight) and shape == weight.shape

    def _patch_late(self):
        """Packed weights stay so, for their size: each layer adds the patches of its own as it runs,
        as ComfyUI has it of layers that find no room on the GPU. Its loading and unloading puts and
        takes these for such layers alone, so that they are set anew after either."""
        for key in filter(self._stays_packed, self.patches):
            layer = comfy.utils.get_attr(self.model, key.rpartition(".")[0])
            late = comfy.model_patcher.LowVramPatch(key, self.patches)
            layer.weight_function = [late, *self.weight_wrapper_patches.get(key, ())]

    def model_state_dict_for_saving(self, model=None, prefix=""):
        """A GGUF's weights as the numbers that they stand for, which any program reads."""
        weights = dict((model or self.model).named_parameters())
        packed = {name for name, weight in weights.items() if gguf.is_packed(weight)}
        quantized = comfy.quant_ops.QuantizedTensor
        if not packed and not self.link.whole:
            if any(isinstance(weight, quantized) for weight in weights.values()):
                # ComfyUI saves integers only of a model that is loaded.
                self.let_comfyui(NeedsComfyUI(_WANTED, lasts=False), run=False)
        saved = super().model_state_dict_for_saving(model, prefix)
        for name in packed:
            saved[name] = _Unpacked(self, prefix + name, weights[name])
        return saved

    def _load_the_rest(self, device):
        """The few small parts that ComfyUI cannot use from where they are, with their patches."""
        for name, part in self.model.named_modules():
            if hasattr(part, "comfy_cast_weights") or getattr(
                part, "comfy_patched_weights", False
            ):
                continue
            weights = dict(part.named_parameters(recurse=False))
            if not weights or next(part.children(), None):
                continue
            for weight in weights:
                self.patch_weight_to_device(f"{name}.{weight}", device_to=device)
            part.to(device)
            part.comfy_patched_weights = True

    def let_comfyui(self, needs, run=True):
        """In the middle of a run, for the reason of an exception: loads all weights. The next run
        begins with the engine again, unless the reason lasts. `run`: as Link.computes()."""
        if isinstance(needs, engine.EngineError):
            # What it says of a tensor is no help where the whole file is of another kind.
            if why := words.of_file(self.link.path):
                needs = engine.NoEngine(why)
        if needs.lasts:
            self.needs_comfyui = str(needs)
        self.link.computes(str(needs), run)
        hooks = self.current_hooks
        self._make_room(self.model_size())
        # Not as another use of the model, which would begin with the engine again.
        super().partially_load(self.load_device, 1e32)
        self.load_the_left()
        if hooks:
            super().patch_hooks(hooks)

    def partially_load(self, device_to, extra_memory=0, force_patch_weights=False):
        # Each use begins here, and does not come to load() where nothing is to be loaded.
        self.link.patcher = weakref.ref(self)
        if self.link.whole and not self.only_comfyui() and not force_patch_weights:
            # Another MODEL of the same file needed ComfyUI, and this one does not.
            self.unpatch_model(self.offload_device)
        if self.link.whole:
            self.link.say(words.in_short(self.link.whole))
        return super().partially_load(device_to, extra_memory, force_patch_weights)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if not unpatch_weights:
            return super().unpatch_model(device_to, unpatch_weights)
        # Has ComfyUI take away what layers are to compute late, too.
        self.model.model_lowvram = True
        super().unpatch_model(None, unpatch_weights)
        self.link.put_back()
        if device_to is not None:
            self.model.to(device_to)
            self.model.device = device_to

    def loaded_size(self):
        return (
            super().loaded_size()
            if self.link.whole or not self.link.running
            else self.model_size()
        )

    def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
        if self.link.whole:
            freed = super().partially_unload(
                device_to, memory_to_free, force_patch_weights
            )
            self._patch_late()
            return freed
        return self.link.shrink(int(memory_to_free))

    def detach(self, unpatch_all=True):
        # Not when only another clone takes its place.
        if unpatch_all:
            self.link.release()
        return super().detach(unpatch_all)

    def pre_run(self):
        super().pre_run()
        self.link.begin()
        if self.link.whole:
            return
        try:
            if reason := self.only_comfyui():
                raise NeedsComfyUI(reason)
            self.link.switch(self.model_options["transformer_options"])
            self.link.start()
        except (NeedsComfyUI, engine.EngineError) as needs:
            self.let_comfyui(needs)

    def cleanup(self):
        options = self.model_options["transformer_options"]
        with controls.keeping(self.link.controls, options):
            super().cleanup()
        self.link.left = []
        self.link.finish()

    # Hooks change weights from call to call: the engine has a set for each combination.

    def patch_hooks(self, hooks):
        if self.link.whole:
            return super().patch_hooks(hooks)
        self.current_hooks = hooks

    def unpatch_hooks(self, whitelist_keys_set=None):
        if self.link.whole or self.hook_backup:
            return super().unpatch_hooks(whitelist_keys_set)
        self.current_hooks = None


def hooks_key(hooks):
    return (
        None
        if hooks is None
        else tuple((hook.hook_ref, hook.strength) for hook in hooks.hooks)
    )


@contextlib.contextmanager
def quiet():
    """Without ComfyUI's line on a model that is loaded only in part."""

    def drop(record):
        return not str(record.msg).startswith("loaded partially")

    logger = logging.getLogger()
    logger.addFilter(drop)
    try:
        yield
    finally:
        logger.removeFilter(drop)
