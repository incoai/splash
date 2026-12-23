"""Where the rows of blocks are, from the rotations that a node gives the blocks.

ComfyUI turns the heads of a row by a table of rotations, a pair of values each, made of
the row's places along time, height and width. The engine makes its own of the places. So
where a node hands a block another table, the places that it stands for go to the engine,
if there are any.
"""

import contextlib
import math

import torch


def places_of(table, frequencies):
    """[row][3], from [..][row][1][pair][2][2]; `frequencies`: those of each axis's pairs, one axis
    after another. None: no places turn the rows so."""
    turned = table.reshape(-1, *table.shape[-3:]).double().cpu()
    angles = torch.atan2(turned[..., 1, 0], turned[..., 0, 0])
    if angles.shape[1] != sum(map(len, frequencies)):
        return None
    places = []
    for own, each in zip(
        frequencies, angles.split(list(map(len, frequencies)), 1), strict=True
    ):
        # The slowest pair tells how often the others have gone round, and these tell it better.
        place = torch.zeros(len(each), dtype=torch.float64)
        for pair in own.argsort().tolist():
            missed = each[:, pair] - place * own[pair] + math.pi
            place += (missed.remainder(2 * math.pi) - math.pi) / own[pair]
        places.append(place)
    again = torch.cat(
        [p[:, None] * f for p, f in zip(places, frequencies, strict=True)], 1
    )
    again = torch.stack([again.cos(), -again.sin(), again.sin(), again.cos()], -1)
    near = max(1e-3, torch.finfo(table.dtype).eps)
    if (again.view(turned.shape) - turned).abs().max() > near:
        return None
    return torch.stack(places, 1).float()


class Whereabouts:
    """At which places the blocks of a call run: `now`, or none for the model's own."""

    def __init__(self, frequencies):
        self.frequencies, self.now = frequencies, None

    def move(self, table, before):
        """From now on those that a table stands for, in place of the one before. Whether there are."""
        if table is before or torch.equal(table, before):
            return True
        if self.frequencies is None or not torch.is_tensor(table):
            return False
        if table.shape != before.shape or table.shape[0] != 1:
            return False
        found = places_of(table, self.frequencies)
        self.now = self.now if found is None else found
        return found is not None

    @contextlib.contextmanager
    def back(self):
        """Has what moves within not last."""
        before = self.now
        try:
            yield
        finally:
            self.now = before
