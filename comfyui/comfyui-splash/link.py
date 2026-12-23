"""The engine's end of a model of ComfyUI's, whether a denoiser, a text encoder or a VAE, and how
its file is opened so that the weights stay there."""

import contextlib
import itertools
import logging
import weakref

import comfy.model_management
import comfy.utils
import torch

from . import engine, gguf, words
from .weights import Weights


def opened(load, take):
    """What ComfyUI's code loads from a file, and whether `take` has Splash compute it. Its weights
    then stay where the file is mapped, in place of a copy in memory, of 8 GB for Z-Image's text
    encoder, that only ComfyUI's own code would look at. Of what Splash does not take they are
    copied after all, as ComfyUI does by itself."""
    module, plain = torch.nn.Module, torch.nn.Module.load_state_dict
    left = []  # in the file: weights, and where they are

    def mapped(self, tensors, strict=True, assign=False):
        types = {
            name: weight.dtype
            for name, weight in (*self.named_parameters(), *self.named_buffers())
        }
        done = plain(self, tensors, strict=strict, assign=True)
        for name, weight in (*self.named_parameters(), *self.named_buffers()):
            if hasattr(
                weight, "state_dict"
            ):  # codes and scales, which ComfyUI never copies
                continue
            # ComfyUI's code counts on the type it has chosen, which a copy would have.
            if weight.dtype != types.get(name, weight.dtype):
                weight.data = weight.data.to(types[name])
            else:
                left.append((weight, weight.data_ptr()))
        return done

    module.load_state_dict = mapped
    try:
        made = load()
    finally:
        module.load_state_dict = plain
    if take(made):
        return made, True
    for weight, place in left:
        if weight.device.type == "cpu" and weight.data_ptr() == place:
            weight.data = weight.data.clone()
    return made, False


class NeedsComfyUI(Exception):
    """Only ComfyUI's own code can compute this, for the reason it says. `lasts`: whether that lies
    in the MODEL itself, and not in what a run gives it."""

    def __init__(self, reason, lasts=True):
        super().__init__(reason)
        self.lasts = lasts


class Link:
    """The engine's end of a model: a process of its own for each file that is loaded, which holds
    the model, its changed weights and what the last run had it keep. `prefix`: what the names of
    the model's weights begin with and the file's do not."""

    title = None  # what ComfyUI and its user call the model
    blocks = ()  # what the names begin with of weights that only the engine reads while it computes
    controls = None  # the ControlNets that the engine takes

    def __init__(self, model, prefix, path, kind, node, part=lambda *_: None):
        self.model, self.node = weakref.ref(model), node
        self.path, self.kind = path, kind
        self.switches = {}  # how the engine is to compute from now on
        # Why ComfyUI computes it all, while its weights are loaded for that.
        self.whole = None
        # ComfyUI's hooks for LoRAs beside layers, of any MODEL, and these LoRAs as nodes loaded
        # them: a hook puts others in a matrix's place, on the GPU.
        self.hooks, self.adapters = weakref.WeakSet(), weakref.WeakKeyDictionary()
        self.left = []  # what ComfyUI was not given to load, as the engine computes with it
        self.patcher = None  # the MODEL or CLIP that was loaded last
        self.stored = {name: value.detach() for name, value in model.named_parameters()}
        self.parts = weakref.WeakKeyDictionary(  # their names, by module
            {part: name for name, part in model.named_modules()}
        )
        self.weights = Weights(self.stored | dict(model.named_buffers()), prefix, part)
        self.run = 0
        self.names = itertools.count(1)
        self.engine = self.end = None
        self._forget()

    def _forget(self):
        """The engine holds nothing."""
        self.loaded = None  # the switches with which it has loaded the model
        self.packed = False  # whether it could multiply the file's weights faster
        self.sets = {}  # by the engine's name: a weight set, and the last run that took it

    @property
    def running(self):
        return self.engine is not None and self.engine.process.poll() is None

    def start(self):
        """Has the engine load the model with the switches of the moment, unless it has."""
        if self.running and self.loaded == self.switches:
            return
        if not self.running:
            self.release()
            started = engine.start(_look())
            # It ends with this model.
            self.engine, self.end = started, weakref.finalize(self, started.close)
            started.give = self.weights.give
        self._forget()  # with the model goes what the engine holds for it
        self.say(f"Splash loads {self.title}")
        try:
            loaded, _ = self.ask(
                {"do": "load", "kind": self.kind, "model": self.path, **self.switches}
            )
        except BaseException:
            self.release()  # an engine without its model
            raise
        self.loaded, self.packed = dict(self.switches), loaded.get("packed", False)
        accepted = loaded.get("updates")
        self.weights.accepted = None if accepted is None else frozenset(accepted)

    def release(self):
        """Ends the engine, and with it everything that it holds."""
        if self.end:
            self.end()
        self.engine = self.end = None
        self._forget()

    def shrink(self, count):
        """Has the engine give back so many bytes, and says how many it gave."""
        if not self.running:
            return 0
        try:
            return self.engine.ask({"do": "shrink", "wanted": count})[0]["freed"]
        except engine.EngineEnded:
            self.release()
            return count

    def ask(self, message, tensors=(), **hears):
        """The engine's answer, unless the user stops the workflow meanwhile."""
        return self.engine.ask(message, tensors, look=_look(), **hears)

    def exchange(self, message, rows, tensors):
        """Rows that the engine makes of others."""
        return self.engine.exchange(message, rows, tensors, look=_look())

    def steadily(self, work):
        """Does what depends on nothing that the engine holds, and once more with another engine if
        that one ends."""
        try:
            self.start()
            return work()
        except engine.EngineEnded as error:
            logging.warning("%s\nStarting it again.", error)
            self.release()
            self.start()
            return work()

    def set_name(self, wanted):
        """The engine's name for a weight set, which it is given unless it has it."""
        return self._name(
            self.sets,
            wanted,
            lambda name: self.ask({"do": "weights", "set": name, **wanted.message()}),
        )

    def _name(self, held, wanted, give):
        for name, (had, _) in held.items():
            if had.same(wanted):
                held[name] = had, self.run
                return name
        self._let_go(held)
        name = next(self.names)
        try:
            give(name)
        except BaseException:
            # The user may stop it once the engine has it.
            self._drop(name)
            raise
        held[name] = wanted, self.run
        return name

    def _let_go(self, held):
        """Of what neither this run nor the one before took."""
        for name in [name for name, (_, run) in held.items() if run < self.run - 1]:
            del held[name]
            self._drop(name)

    def _drop(self, name):
        """Has the engine forget a name, if it is there and knows it."""
        with contextlib.suppress(engine.EngineError):
            self.engine.ask({"do": "drop", "name": name})

    def computes(self, reason, run=True):
        """From now on ComfyUI computes it all. `run`: whether a run waits for that, and it is not the
        weights alone that are wanted."""
        if any(map(gguf.only_the_engine_reads, self.model().parameters())):
            why = f"Splash cannot compute this: {reason}. {gguf.ENGINE_ONLY}"
            words.toast(self.node, why)
            raise RuntimeError(why)
        self.whole = reason
        if run:
            words.warn(self.node, self.title, reason)
        self.release()

    def begin(self):
        self.run += 1

    def finish(self):
        pass

    def say(self, text):
        """Under the node that loaded the model."""
        words.show(self.node, text)

    def put_back(self):
        """Gives the model its weights in the mapped file again, in place of those that were moved."""
        for name, stored in self.stored.items():
            comfy.utils.set_attr_param(self.model(), name, stored)
        self.whole = None


def _look():
    return comfy.model_management.throw_exception_if_processing_interrupted
