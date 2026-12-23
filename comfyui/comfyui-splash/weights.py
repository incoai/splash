"""What ComfyUI's nodes change in a model's weights, as the engine takes it.

A ModelPatcher holds by the name of each weight what is to change it, whichever node put
it there. A low-rank update goes to the engine as it is, two matrices and a strength. Of
anything else (LoKr, LoHa, DoRA, differences, another model's weights) ComfyUI's own code
computes the changed weight from the stored one, in the stored one's format, and the
engine takes that in the stored one's place.

Nothing is written to the disk. The engine hears the names, types and shapes, and asks for
the tensors of a block when it comes to it: a changed weight is computed then, and is gone
here once it is sent. What the engine still has it knows by its source's number.
"""

import itertools
import weakref
from dataclasses import dataclass, field

import comfy.float
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import torch
from comfy.weight_adapter import LoRAAdapter

from . import gguf

TYPES = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.float8_e4m3fn: "F8_E4M3",
}


class Source:
    """Tensors that belong together, of which only the types and shapes are known until `make`
    gives them by name. `holds`: what they are made of, which stays as it is."""

    def __init__(self, number, holds, like, make):
        self.number, self.holds, self.make = number, holds, make
        self.tensors = {
            name: [TYPES[t.dtype], list(t.shape)] for name, t in like.items()
        }

    def member(self, **more):
        return {"id": self.number, "tensors": self.tensors} | more

    def give(self, names):
        """Some of them, as they were announced."""
        made, kinds = self.make(), {kind: dtype for dtype, kind in TYPES.items()}
        for name in names:
            kind, shape = self.tensors[name]
            tensor = made[name].to(kinds[kind])
            assert list(tensor.shape) == shape, (
                f"{name} is {list(tensor.shape)}, not {shape}"
            )
            yield tensor


@dataclass(eq=False)
class WeightSet:
    """What the engine runs a model with: low-rank updates, each source's with a strength, over the
    model's own weights or those that take their place."""

    updates: list = field(default_factory=list)
    replaced: list = field(default_factory=list)

    def message(self):
        return {
            "updates": [
                source.member(strength=strength) for source, strength in self.updates
            ],
            "replaced": [source.member() for source in self.replaced],
        }

    def changes(self, prefix):
        """Whether a name in it begins so."""
        sources = [*(source for source, _ in self.updates), *self.replaced]
        return any(name.startswith(prefix) for s in sources for name in s.tensors)

    def same(self, other):
        def key(s):
            return (
                [(u.number, x) for u, x in s.updates],
                [r.number for r in s.replaced],
            )

        return key(self) == key(other)


class Weights:
    """Makes the sets of one model. `stored`: its weights by name as its file has them; `prefix`:
    what these names begin with and the file's do not; `part`: names a part of a module's outputs
    as LoRAs do."""

    def __init__(self, stored, prefix, part):
        self.stored, self.prefix, self.part = stored, prefix, part
        self.accepted = None  # the modules whose updates the engine takes; none: all
        # By what they are made of, and by number, as long as a set has them.
        self.known, self.sources = (
            weakref.WeakValueDictionary(),
            weakref.WeakValueDictionary(),
        )
        self.numbers = itertools.count(1)

    def give(self, number, names):
        return self.sources[number].give(names)

    def set_of(self, patches, patcher):
        """That of `patches`, as a ModelPatcher has them: by weight, a list of strength, what
        changes it, the strength of what it changes, a part of it, and a function."""
        plain, replaced = {}, []
        for key, found in patches.items():
            if all(self._goes_as_it_is(key, patch) for patch in found):
                plain[key] = [patch for patch in found if patch[0]]
            else:
                replaced.append(self._replacement(key, found, patcher))
        return WeightSet(list(self._updates(plain)), replaced)

    def _source(self, what, holds, like, make):
        """`what` names objects by their ids, which `holds` keeps from being anything else's."""
        if not (source := self.known.get(what)):
            source = self.known[what] = Source(next(self.numbers), holds, like, make)
            self.sources[source.number] = source
        return source

    def _goes_as_it_is(self, key, patch):
        module, _, kind = key.removeprefix(self.prefix).rpartition(".")
        if kind != "weight" or not low_rank(patch):
            return False
        if self.accepted is not None and module not in self.accepted:
            return False
        span = patch[3]
        return span is None or (
            span[0] == 0 and self.part(module, *span[1:]) is not None
        )

    def _updates(self, patches):
        """Those that a node added at once are one source, so that another strength of one LoRA
        leaves all matrices as they are."""
        groups = {}
        for key, found in patches.items():
            for index, patch in enumerate(found):
                group = getattr(patch[1], "splash_call", None) or ("alone", index)
                groups.setdefault((group, patch[0]), []).append((key, patch))
        for (_, strength), found in groups.items():
            tensors = {}
            for key, (_, adapter, _, span, _) in found:
                module = key.removeprefix(self.prefix).removesuffix(".weight")
                module = self.part(module, *span[1:]) if span else module
                up, down, alpha = adapter.weights[:3]
                tensors[f"{module}.lora_A.weight"] = _readable(down)
                tensors[f"{module}.lora_B.weight"] = _readable(up)
                if alpha is not None:
                    tensors[f"{module}.alpha"] = torch.tensor(float(alpha))
            weights = [adapter.weights for _, (_, adapter, *_) in found]
            what = tuple(
                (key, id(w[0]), id(w[1]), w[2])
                for (key, _), w in zip(found, weights, strict=True)
            )
            yield (
                self._source(what, weights, tensors, lambda tensors=tensors: tensors),
                float(strength),
            )

    def _replacement(self, key, found, patcher):
        name, stored = key.removeprefix(self.prefix), self.stored[key]
        # Not the MODEL itself: others with the same patches take this source too, and outlive it.
        model, device = weakref.ref(patcher.model), patcher.load_device
        shape = comfy.lora.calculate_shape(found, stored, key)
        like = named(name, stored)
        for n, t in like.items():
            size = shape
            if n != name:
                size = (shape[0], *t.shape[1:]) if t.dim() else ()
            elif t.shape != stored.shape:  # NVFP4, which has two values in a column
                size = shape[0], shape[1] * t.shape[1] // stored.shape[1]
            like[n] = torch.empty(size, dtype=t.dtype, device="meta")

        def make():
            return named(name, changed_weight(model(), device, key, stored, found))

        return self._source((key, tuple(map(_identity, found))), found, like, make)


def named(name, weight):
    """A weight's tensors as its file has them: one, or codes and scales. One of a GGUF is numbers
    once it is changed."""
    if gguf.is_packed(weight):
        return {name: torch.empty(weight.shape, dtype=torch.bfloat16, device="meta")}
    return weight.state_dict(name) if hasattr(weight, "state_dict") else {name: weight}


def low_rank(patch):
    _, what, strength_model, _, function = patch
    return (
        isinstance(what, LoRAAdapter)
        and strength_model == 1.0
        and function is None
        and what.weights[0].dim() == what.weights[1].dim() == 2
        and all(
            more is None for more in what.weights[3:]
        )  # a Tucker core, DoRA's scale, a new shape
    )


def _identity(patch):
    strength, what, strength_model, span, function = patch
    return strength, id(what), strength_model, span, id(function)


def _readable(tensor):
    return (
        tensor
        if tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
        else tensor.float()
    )


def changed_weight(model, device, key, stored, patches):
    """A weight with its patches, as ComfyUI computes it when it loads a model: in the stored one's
    format, rounded by the same random numbers."""
    _, store, restore = comfy.model_patcher.get_key_weight(model, key)
    kind = comfy.model_management.lora_compute_dtype(device)
    weight = comfy.model_management.cast_to_device(stored, device, kind, copy=True)
    if restore is not None:
        weight = restore(weight, inplace=True)
    # A hook may change a model by the difference to another, from the weight as it was.
    original = {key: [(stored, None)]}
    weight = comfy.lora.calculate_weight(
        patches, weight, key, original_weights=original
    )
    seed = comfy.utils.string_to_seed(key)
    if store is not None:
        return store(weight, inplace_update=False, seed=seed, return_weight=True)
    return comfy.float.stochastic_rounding(weight, stored.dtype, seed=seed)
