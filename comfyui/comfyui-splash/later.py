"""Rows that the engine is to compute once somebody looks at them.

ComfyUI's forward hands the rows of one block to the next. In between, a patch may
look at them, and mostly none does: so a block's rows are a tensor that knows its shape
alone, and a run of blocks is one request to the engine. A part of such rows is as lazy,
as Z-Image's forward cuts them for every patch, whether it reads them or not.

A prompt's states are such rows too. Mostly nobody looks at those of a negative prompt:
without CFG a sampler has no use for them, yet workflows and nodes encode it.
"""

import weakref

import torch
from torch.utils._pytree import tree_leaves, tree_map_only

# Views, which show what is written into the whole later on.
_PARTS = {
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.select.int,
    torch.ops.aten.narrow.default,
    torch.ops.aten.view.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.detach.default,
}
# Copies, which do not.
_COPIES = {torch.ops.aten.cat.default, torch.ops.aten.index.Tensor}


class Later(torch.Tensor):
    """`make`: gives the tensor, which `like` has the shape, type and device of. `copies`: those of
    it, and of whatever else is a view of the same, that are not made yet."""

    @staticmethod
    def __new__(cls, like, device, make, copies=None):
        return torch.Tensor._make_wrapper_subclass(
            cls, like.shape, dtype=like.dtype, device=device
        )

    def __init__(self, like, device, make, copies=None):
        self._make, self._made = make, None
        self._copies = weakref.WeakSet() if copies is None else copies

    __torch_function__ = torch._C._disabled_torch_function_impl
    __hash__ = torch.Tensor.__hash__

    @property
    def made(self):
        return self._made is not None

    def now(self):
        """The tensor itself, from now on the only one: what changes it changes this."""
        if self._made is None:
            self._made, self._make = self._make(), None
            while self._copies:  # before anybody can write into what they are copies of
                self._copies.pop().now()
        return self._made

    def untyped_storage(self):
        """The memory that it takes, none until it is made: ComfyUI's cache asks for that of all
        that nodes gave it."""
        return self._made.untyped_storage() if self.made else torch.UntypedStorage(0)

    @classmethod
    def __torch_dispatch__(cls, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function._can_decompose():  # as `to` the type that it has, in inference mode
            return function.decompose(*args, **kwargs)
        wholes = [each for each in tree_leaves(args) if isinstance(each, cls)]
        if function in _PARTS and not args[0].made:
            return cls._after(function, args, kwargs, wholes[0]._copies)
        if function in _COPIES and not any(whole.made for whole in wholes):
            copy = cls._after(function, args, kwargs)
            for whole in wholes:
                whole._copies.add(copy)
            return copy
        args, kwargs = tree_map_only(cls, cls.now, (args, kwargs))
        return function(*args, **kwargs)

    @classmethod
    def _after(cls, function, args, kwargs, copies=None):
        """What a function makes of rows that are not made yet, no sooner than they are."""

        def shape(tensor):
            if tensor.dtype == torch.bool:  # a choice of rows, whose count is its shape
                return tensor.nonzero(as_tuple=True)[0].to("meta")
            return torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")

        def make():
            return function(*tree_map_only(cls, cls.now, args), **kwargs)

        device = next(e.device for e in tree_leaves(args) if isinstance(e, cls))
        like = function(*tree_map_only(torch.Tensor, shape, args), **kwargs)
        return cls(like, device, make, copies)


def now(tensor):
    return tensor.now() if isinstance(tensor, Later) else tensor
