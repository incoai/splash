"""A LoopRes adapter's manifest and weights, as Sabi-Noema-1.5 ships them.

The model's authors publish its loop as a folder holding adapter_config.json,
their vLLM plugin's manifest, and adapter.safetensors, its router's 23 BF16
tensors, which --loop-adapter serves over a Qwen3.8-27B target: its middle
layers run twice, and at the entry of each superblock of the second pass and
at the loop's exit a router replaces the residual with a mixture of the
residuals before it (the engine's Qwen3_8 target implements it). The engine's
descriptor reads and checks both files itself (model/ModelDescriptor.mm,
withLoopResAdapter); a start checks them here too, before the engine starts,
so an adapter this release cannot serve fails at once, naming the file and
the key, rather than as an engine refusal.
"""

import json
import struct
from math import prod
from pathlib import Path

from install.models import ModelError

# The files a LoopRes adapter's folder holds, beside one another.
MANIFEST = "adapter_config.json"
WEIGHTS = "adapter.safetensors"
FILES = (MANIFEST, WEIGHTS)

# The tensors its safetensors holds, BF16 each: the router's low-rank queries
# (A_q, B_q) per site, 8 superblocks and the exit, its per-pass keys and
# relative biases, and its RMSNorm scales.
TENSORS = {
    **{f"loopres.A_q.{site}": (128, 5120) for site in range(9)},
    **{f"loopres.B_q.{site}": (5120, 128) for site in range(9)},
    "loopres.k_loop": (25, 5120),
    "loopres.norm_key.weight": (5120,),
    "loopres.norm_query.weight": (5120,),
    "loopres.rel_bias": (9, 8, 25),
    "loopres.w_pseudo": (2, 9, 5120),
}

# The loop this release serves: the Qwen3.8-27B target's core layers 16..48,
# in superblocks of 4, twice, with each pass's KV and state.
LOOP_START = 16
LOOP_END = 48
SUPERBLOCK = 4
PASSES = 2
QUERY_RANK = 128
HEADS = 8


def passes(folder):
    """How many times a token runs the middle layers, as the LoopRes
    adapter's manifest in folder names it (num_loops), None where the folder
    holds no LoopRes manifest."""
    try:
        counted = json.loads((Path(folder) / MANIFEST).read_bytes())["num_loops"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return counted if type(counted) is int else None


def _whole(manifest, key, expected):
    """The whole number a manifest's key names, as its folder ships it or as
    this release serves it: a value of another type, or another number, is
    refused naming the key (a bool is not a number, and neither is 2.0)."""
    value = manifest.get(key, expected)
    if type(value) is not int or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected}"
        )
    return value


def _flag(manifest, key, expected):
    """The true or false a manifest's key names, as its folder ships it or
    as this release serves it: a value of another type is refused."""
    value = manifest.get(key, expected)
    if type(value) is not bool or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected!r}"
        )


def _word(manifest, key, expected):
    """The word a manifest's key names, as its folder ships it or as this
    release serves it: a value of another type or another word is refused."""
    value = manifest.get(key, expected)
    if not isinstance(value, str) or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected!r}"
        )


def validate(folder):
    """The passes the LoopRes adapter in folder names, its manifest and its
    weights checked first: the values the engine implements (the loop span,
    two passes, superblocks, the window, the prelude, the exit router, the
    query's rank and heads, no LoRA, the A_FULL state policy a config states)
    and every tensor the router reads, by name, type and shape. A manifest
    that asks for anything else, or weights the router would not read whole,
    is refused, naming the key or tensor; one that merely carries keys this
    release ignores (the authors' own carries several, inert) serves."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / MANIFEST).read_bytes())
    except OSError as error:
        raise ModelError(f"cannot read the LoopRes adapter's {MANIFEST}: {error}") from None
    except ValueError as error:
        raise ModelError(f"the LoopRes adapter's {MANIFEST} is not JSON: {error}") from None
    if not isinstance(manifest, dict):
        raise ModelError(f"the LoopRes adapter's {MANIFEST} must be an object")
    if "num_loops" not in manifest:
        raise ModelError(f"the LoopRes adapter's {MANIFEST} names no num_loops")
    for key, expected in (
        ("loop_start", LOOP_START),
        ("loop_end", LOOP_END),
        ("num_loops", PASSES),
        ("loopres_query_rank", QUERY_RANK),
        ("loopres_num_heads", HEADS),
        ("lora_rank", 0),
        ("gate_lora_rank", 0),
        ("coda_lora_rank", 0),
    ):
        _whole(manifest, key, expected)
    if (LOOP_END - LOOP_START) % SUPERBLOCK:
        raise ModelError("the LoopRes adapter's loop is not superblock aligned")
    _word(manifest, "loopres_granularity", "superblock")
    _flag(manifest, "loopres_include_prelude", True)
    _flag(manifest, "loopres_exit_attn", True)
    _flag(manifest, "per_pass_lora", False)
    window = manifest.get("loopres_window", 2)
    if type(window) is not int or not 0 <= window <= 2:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loopres_window {window!r}, "
            "which this release cannot serve: 0..2"
        )
    policy = manifest.get("state_policy", "A_FULL")
    if policy != "A_FULL":
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names state_policy {policy!r}, "
            "which this release cannot serve: A_FULL"
        )
    # An absent max_loops is 2 * num_loops - 1, as the engine reads it.
    maximum = manifest.get("max_loops", 2 * PASSES - 1)
    if type(maximum) is not int or maximum < manifest["num_loops"]:
        raise ModelError("the LoopRes adapter's max_loops is under its num_loops")
    if window >= maximum:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loopres_window {window!r}, "
            f"which must be under its max_loops {maximum}"
        )
    return _validate_weights(folder / WEIGHTS, manifest["num_loops"])


def _validate_weights(path, passes):
    """The router's tensors, by name, type and shape, from the safetensors
    header at the front of the file: its 8-byte little-endian JSON length,
    then the JSON, then the data the header's offsets name, each of which
    must lie inside the file and hold the tensor whole."""
    try:
        stored = path.stat().st_size
        with path.open("rb") as file:
            front = file.read(8)
            if len(front) < 8:
                raise ValueError("truncated header length")
            size = struct.unpack("<Q", front)[0]
            if size > 1 << 24:
                raise ValueError("header too large")
            header = json.loads(file.read(size))
    except OSError as error:
        raise ModelError(f"cannot read the LoopRes adapter's {WEIGHTS}: {error}") from None
    except ValueError as error:
        raise ModelError(f"the LoopRes adapter's {WEIGHTS} is unreadable: {error}") from None
    if not isinstance(header, dict):
        raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no tensor header")
    found = {name: info for name, info in header.items() if name != "__metadata__"}
    for name, shape in TENSORS.items():
        if name not in found:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no {name}")
        info = found[name]
        if not isinstance(info, dict):
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no {name} header")
        if info.get("shape") != list(shape):
            raise ModelError(
                f"the LoopRes adapter's {WEIGHTS} holds {name} "
                f"{info.get('shape')}, not {list(shape)}"
            )
        if info.get("dtype") != "BF16":
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds a {name} that is not BF16")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
        ):
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} names {name} no data range")
        start, end = offsets
        if not 0 <= start <= end or end - start != prod(shape) * 2:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no whole {name}")
        if 8 + size + end > stored:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} is truncated before {name}")
    for name in found:
        if name not in TENSORS:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds a tensor this release does not read: {name}")
    return passes
