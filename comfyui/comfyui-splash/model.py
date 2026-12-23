"""A diffusion model of ComfyUI's whose steps Splash's engine computes.

The model is ComfyUI's own, opened by its own loader: until something moves its weights
to the GPU it takes no memory, as they stay in the mapped file. Only its innermost
forward is ours, inside every wrapper that a node may put around the model. It takes one
of three ways for each call:

- the engine computes the whole step, with the ControlNets that it knows;
- the engine computes the blocks, and ComfyUI's forward the rest, with the patches that
  nodes put between the blocks;
- ComfyUI computes it all, where a node changes what happens inside a block.

So a workflow does what it does in ComfyUI, and the log says why where it is slower. That
is so too where there is no engine, or it cannot compute a file or a size.
"""

import contextlib
import sys
import time
import weakref

import comfy.model_management
import comfy.sd
import comfy.utils
import safetensors
import torch

from . import controls, engine, gguf, words
from .between import Block, as_type, between, inside, watched
from .families import FAMILIES
from .later import now
from .link import Link, NeedsComfyUI, opened
from .patcher import SplashPatcher, is_plain
from .places import Whereabouts

# How the engine computes a denoiser unless the node Splash Options says otherwise: what its
# attention rounds to, none being what the file asks for; whether the Neural Engine takes a share;
# and whether a video attends sparsely.
SWITCHES = {
    "attention_activations": None,
    "packed_weights": None,
    "ane": True,
    "sparse_attention": False,
}


def open_model(path, node=None):
    """The MODEL of a denoiser's file: ComfyUI's own if Splash does not know it. `node`: the id of
    the node that loads it, which shows who computes."""

    def load():
        return load_file(path)

    with words.told(node):
        patcher, known = opened(load, lambda made: take_model(made, path, node))
    if not known:
        words.not_known(node, patcher.model, [f.name for f in FAMILIES.values()])
    return patcher


def load_file(path):
    """ComfyUI's model of a file, also of those that ComfyUI itself does not read: GGUF, and fp8 with
    torchao's names."""
    options = {}
    if gguf.is_gguf(path):
        tensors, options = gguf.read(path), {"custom_operations": gguf.Operations}
    elif not (tensors := _from_torchao(path)):
        return comfy.sd.load_diffusion_model(path, disable_dynamic=True)
    made = comfy.sd.load_diffusion_model_state_dict(
        tensors, options, disable_dynamic=True
    )
    if made is None:
        raise gguf.Unreadable("ComfyUI knows no model that is made as this file is")
    # For who opens the file again.
    made.cached_patcher_init = load_file, (path,)
    return made


def _from_torchao(path):
    """The tensors of a file whose fp8 weights have torchao's names by those that ComfyUI has for
    them; none for any other file."""
    if not path.endswith(".safetensors"):
        return None
    codes, scales = "._weight_qdata", "._weight_scale"
    with safetensors.safe_open(path, "pt") as file:
        if not any(name.endswith(codes) for name in file.keys()):
            return None
    says = torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)
    tensors = {}
    for name, tensor in comfy.utils.load_torch_file(path).items():
        module = name.removesuffix(codes)
        if module != name:
            name, tensors[f"{module}.comfy_quant"] = f"{module}.weight", says
        tensors[name.replace(scales, ".weight_scale")] = tensor
    return tensors


def take_model(patcher, path, node=None):
    """Has Splash compute a MODEL that ComfyUI has just loaded from this file as it is, if it knows
    the model."""
    family = _family_of(patcher)
    if family is None or not is_plain(patcher):
        return False
    patcher.model.splash = Denoiser(patcher.model, family, path, node)
    patcher.__class__ = SplashPatcher
    return True


def title_of(patcher):
    """What a MODEL is called that ComfyUI has loaded, or None if Splash does not know it."""
    family = _family_of(patcher)
    return family and family.title(patcher.model.diffusion_model)


def _family_of(patcher):
    config = getattr(patcher.model, "model_config", None)
    return config and FAMILIES.get(config.unet_config.get("image_model"))


class NetFile:
    """A ControlNet that the engine has."""

    def __init__(self, path):
        self.path = path

    def same(self, other):
        return self.path == other.path


class Denoiser(Link):
    def __init__(self, model, family, path, node):
        self.refused = {}  # by the file of a ControlNet that the engine does not take: why
        self.noticed = None  # why its nets go by hand-over, as the page was told last
        super().__init__(model, "diffusion_model.", path, "denoiser", node, family.part)
        self.family, self.controls = family, family.controls
        self.title = family.title(model.diffusion_model)
        self.blocks = tuple(f"diffusion_model.{names}." for names in family.lists)
        self.switch({})
        self.module = weakref.ref(model.diffusion_model)
        self.begin()
        # Neither may hold the model, which ends the engine as it goes.
        model.diffusion_model._forward = self.forward
        model.get_dtype_inference = self.get_dtype
        if hasattr(model.diffusion_model, "preprocess_text_embeds"):
            model.diffusion_model.preprocess_text_embeds = self.preprocess_text

    def _forget(self):
        super()._forget()
        self.held = {}  # by the engine's name: what each conditioning has in common through a run
        self.nets = {}  # by the engine's name: a ControlNet, and the last run that took it

    def switch(self, options):
        """Has the engine compute as Splash Options says in a MODEL's `transformer_options`."""
        self.switches = SWITCHES | options.get("splash", {})
        # Of no other model it is worth to load it again for that.
        self.switches["sparse_attention"] &= self.family.videos

    def begin(self):
        super().begin()
        self.bar = None
        self.took = {}  # the seconds of each step
        self.asked, self.over = False, False
        self.apart = None  # why the ControlNets of this run are not the engine's

    def finish(self):
        """Says what became of the run, once, though two MODELs of this file may have been in it."""
        if self.over or self.whole:
            return
        self.over = True
        if self.took:
            count = f"{len(self.took)} step{'s' * (len(self.took) > 1)}"
            hint = f". {words.FASTER}" if self.packed else ""
            words.tell(self.node, f"Splash computed {count}, {self._each()}{hint}")
        elif self.asked or sys.exc_info()[0]:
            self.say("The run ended before Splash had computed a step")
        else:
            reason = words.of_node("computes it with code of its own")
            words.warn(self.node, self.title, reason)

    def _each(self):
        return f"{words.seconds(sum(self.took.values()) / len(self.took))} a step"

    def own_type(self):
        """What ComfyUI computes in: the type that a node has chosen, or else the model's."""
        model = self.model()
        return type(model).get_dtype_inference(model)

    def get_dtype(self):
        """Latents reach the engine as the sampler has them, and ComfyUI's code in its own type."""
        if self.whole or self._patcher() is None:
            return self.own_type()
        return torch.float32

    def _patcher(self):
        patcher = self.model().current_patcher
        return patcher if isinstance(patcher, SplashPatcher) else None

    def preprocess_text(self, states):
        """The engine refines MiniMax's prompt, and ComfyUI's forward does if nobody has."""
        if self.whole or self._patcher() is None:
            return type(self.module()).preprocess_text_embeds(self.module(), states)
        return states

    # One call of the model.

    @torch.compiler.disable
    def forward(self, *args, **kwargs):
        module, patcher = self.module(), self._patcher()
        if patcher is None or self.whole:
            return self._comfyui(module, args, kwargs)
        self.asked = True
        call, began = self.family.call(module, args, kwargs), time.monotonic()
        self.switch(call["transformer_options"])
        step, steps = place(self.family.sigma(call, 0), call["transformer_options"])
        try:
            # At every call: a node may reach into the model in the middle of a run.
            if reason := patcher.only_comfyui():
                raise NeedsComfyUI(reason)
            if reason := self.only_comfyui(module, call):
                raise NeedsComfyUI(reason, lasts=False)
            if step not in self.took:
                each = f", {self._each()}" if self.took else ""
                self.say(f"Splash computes: step {step + 1} of {steps}{each}")
            made = self._engine(module, patcher, call)
            if made is None and patcher.current_hooks:
                raise NeedsComfyUI(
                    "weight hooks and patches between blocks come together",
                    lasts=False,
                )
            if made is None:
                patcher.load_the_left()
                made = self._blocks(module, patcher, call, args, kwargs)
        except (NeedsComfyUI, engine.EngineError) as needs:
            patcher.let_comfyui(needs)
            return self._comfyui(module, args, kwargs)
        self.took[step] = self.took.get(step, 0) + time.monotonic() - began
        return made

    def only_comfyui(self, module, call):
        """What about this call keeps the engine from computing it, if anything does."""
        if comfy.model_management.in_training:
            return "it is being trained"
        return inside(call["transformer_options"]) or self.family.only_comfyui(
            module, call
        )

    def _comfyui(self, module, args, kwargs):
        args, kwargs = as_type((args, kwargs), self.own_type())
        return type(module)._forward(module, *args, **kwargs)

    def _engine(self, module, patcher, call):
        """A whole step, with the ControlNets of the call. None where a node wants the rows between
        the blocks, as that of a ControlNet does which the engine does not take."""
        patches, rest = controls.at_work(self.controls, call["transformer_options"])
        if why := patches and (self.apart or self._refusal(patches, rest)):
            return self._leave_nets(why)
        if between(rest):
            return None
        blocks = len(getattr(module, self.family.lists[-1]))
        nets = controls.of_call(self.controls, patches, call, module, blocks)
        if nets is None:
            return self._leave_nets("this ComfyUI has it in another form")
        alone = call | {"transformer_options": rest}

        def step(row):
            return self._step(module, patcher, alone, row, nets)

        try:
            rows = range(self.family.count(call))
            velocities = [self.steadily(lambda row=row: step(row)) for row in rows]
        except engine.EngineError as error:
            if not nets or isinstance(error, engine.EngineEnded):
                raise
            # What it says of a tensor is no help where the whole file is of another kind.
            paths = [net.path for net in nets]
            self.refused |= {p: why for p in paths if (why := words.of_net(p))}
            whys = [self.refused[path] for path in paths if path in self.refused]
            return self._leave_nets(next(iter(whys), str(error)))
        return self.family.output(module, call, velocities)

    def _refusal(self, patches, rest):
        """Why ComfyUI is to compute these ControlNets of a MODEL, if it is; `rest`: the options without
        them."""
        if between(rest):
            return words.of_node("works between its blocks too")
        for patch in patches:
            path = controls.file_of(patch.model_patch)
            if why := self.controls.flaw(patch) or self.refused.get(path):
                return why
            if not path:
                return "a node changes its weights, or it is not of the node Load Model Patch"
        return None

    def _leave_nets(self, why):
        """For the rest of the run ComfyUI computes them, which its log says each time."""
        if not self.apart:
            node = self.node if why != self.noticed else None
            words.notice(node, f"the ControlNet of {self.title}", why)
        self.apart = self.noticed = why

    def takes(self, options):
        """The MODEL_PATCHes of ControlNets among a MODEL's options whose weights it does not need
        in ComfyUI, as the engine computes them."""
        patches, rest = controls.of_model(self.controls, options)
        if self._refusal(patches, rest):
            return []
        return [patch.model_patch for patch in patches]

    def _step(self, module, patcher, call, row, nets):
        message, tensors = self._message(module, patcher, call, row, nets)
        rows = self.family.rows(module, call, row)
        progress = self._progress(*place(message["sigma"], call["transformer_options"]))
        _, velocity = self.ask(
            {"do": "step", **message}, [*rows, *tensors], progress=progress
        )
        velocities = velocity.split([r.numel() for r in rows])
        return [
            v.view(r.shape).to(r.device) for v, r in zip(velocities, rows, strict=True)
        ]

    def _message(self, module, patcher, call, row, nets=(), places=None):
        """What says of a call which rows it is about, and at which noise level; `places`: of the rows,
        in place of their own."""
        sequence = self.family.sequence(module, call, row)
        if places is not None:
            sequence.places = [places]
        self._let_go(self.nets)
        for net in nets:
            sequence.add_control(self._net_name(net.path), net, row)
        weights = self.set_name(patcher.weight_set())

        def give(name):
            self.ask(
                {"do": "hold", "name": name, "set": weights, **sequence.message()},
                sequence.tensors(),
            )

        # With a weight set the engine has dropped what it held for it.
        self.held = {name: self.held.get(name, {}) for name in self.sets}
        level, tensors = self.family.level(module, call, row)
        schedule = call["transformer_options"].get("sample_sigmas")
        schedule = [] if schedule is None else schedule.tolist()
        return {
            "held": self._name(self.held[weights], sequence, give),
            "schedule": schedule,
            **level,
        }, tensors

    def _net_name(self, path):
        def give(name):
            try:
                self.ask({"do": "control", "name": name, "model": path})
            except engine.EngineEnded:
                raise
            except engine.EngineError as error:
                self.refused[path] = str(error)
                raise

        return self._name(self.nets, NetFile(path), give)

    def _progress(self, step, steps):
        """Moves ComfyUI's bar within a step, never back: a step may ask for several latents."""

        def progress(done, total):
            if self.bar is None or self.bar.total != steps * total:
                self.bar = comfy.utils.ProgressBar(steps * total)
            if (value := step * total + done) > self.bar.current:
                self.bar.update_absolute(value)

        return progress

    # ComfyUI's forward around the engine's blocks.

    def _blocks(self, module, patcher, call, args, kwargs):
        messages = {}

        def one(row, rows, names, first, end, places):
            key = row, self.engine.process.pid, id(places)
            if key not in messages:
                made = self._message(module, patcher, call, row, places=places)
                # With the places, whose id is no others' as long as they are here.
                messages[key] = *made, places
            about, tensors, _ = messages[key]
            part = {
                "do": "blocks",
                "list": names,
                "first": first,
                "end": end,
                "rows": list(rows.shape),
            }
            return self.exchange(part | about, rows, tensors)

        def run(start, *blocks):
            start = now(start)
            batch = start if start.dim() == 3 else start[None]
            made = [
                self.steadily(lambda i=i, r=r: one(i, r, *blocks))
                for i, r in enumerate(batch)
            ]
            return torch.stack(made).view(start.shape)

        with contextlib.ExitStack() as stack:
            where = Whereabouts(self.family.frequencies(module))
            options = watched(call["transformer_options"], where, self.family.table)
            for names in self.family.lists:
                for index, block in enumerate(getattr(module, names)):
                    block.forward = Block(run, names, index, where)
                    stack.callback(block.__dict__.pop, "forward", None)
            args, kwargs = as_type((args, kwargs), self.own_type())
            args = [options if a is call["transformer_options"] else a for a in args]
            kwargs = {
                k: options if v is call["transformer_options"] else v
                for k, v in kwargs.items()
            }
            return type(module)._forward(module, *args, **kwargs)


def place(sigma, options):
    """Which step of a run a noise level belongs to, counted from 0, and of how many."""
    schedule = options.get("sample_sigmas")
    levels = [] if schedule is None else schedule.tolist()[:-1]
    sigma *= 1 - 1e-6  # MiniMax's comes back from thousandths in fp32
    step = max((i for i, level in enumerate(levels) if level >= sigma), default=0)
    return step, max(len(levels), 1)
