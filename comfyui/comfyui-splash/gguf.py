"""Files in GGUF for ComfyUI's own code: its model of such a file, whose weights stay as the file has
them, where the file is mapped.

Splash's engine reads the file by itself. ComfyUI's model of it is there for all else: to tell which
model it is, for the layers around the blocks where a node looks between them, for what nodes change
in weights, and to compute what the engine cannot. Then each layer's weights become numbers as it runs.
"""

import mmap
import struct
from dataclasses import dataclass

import comfy.float
import comfy.ops
import comfy.quant_ops
import torch
from comfy_kitchen.tensor.base import BaseLayoutParams, QuantizedLayout

_LAYOUT = "SplashGGUFLayout"
# What some programs put before the names of a denoiser's weights.
_PREFIX = "model.diffusion_model."
# llama.cpp's names of a text encoder's weights, by its architectures, for those that ComfyUI has.
_ENCODERS = ("qwen3", "qwen3vl")
_PARTS = (
    ("token_embd.", "model.embed_tokens."),
    ("output_norm.", "model.norm."),
    ("blk.", "model.layers."),
    (".attn_norm.", ".input_layernorm."),
    (".ffn_norm.", ".post_attention_layernorm."),
    (".attn_q_norm.", ".self_attn.q_norm."),
    (".attn_k_norm.", ".self_attn.k_norm."),
    (".attn_q.", ".self_attn.q_proj."),
    (".attn_k.", ".self_attn.k_proj."),
    (".attn_v.", ".self_attn.v_proj."),
    (".attn_output.", ".self_attn.o_proj."),
    (".ffn_gate.", ".mlp.gate_proj."),
    (".ffn_up.", ".mlp.up_proj."),
    (".ffn_down.", ".mlp.down_proj."),
)
_NUMBERS = {0: torch.float32, 1: torch.float16, 30: torch.bfloat16}
# How the values of a file's header are packed, by their type; 8 is text and 9 a list.
_VALUES = dict(enumerate("BbHhIif?")) | {10: "Q", 11: "q", 12: "d"}


ENGINE_ONLY = "ComfyUI cannot compute with weights of this GGUF's type. Take a file in Q4_K or the like"


class Unreadable(ValueError):
    """A file that ComfyUI cannot have a model of here, and why, in words.py's words."""


class NotOurs(Unreadable):
    """One of a model that Splash does not have."""


def is_gguf(path):
    with open(path, "rb") as file:
        return file.read(4) == b"GGUF"


class _Header:
    """Reads a file's header, one value after another."""

    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, form):
        value = struct.unpack_from("<" + form, self.data, self.at)
        self.at += struct.calcsize("<" + form)
        return value if len(value) > 1 else value[0]

    def text(self):
        length = self.take("Q")
        self.at += length
        return bytes(self.data[self.at - length : self.at]).decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind != 9:
            return self.take(_VALUES[kind])
        kind, count = self.take("IQ")
        return [self.value(kind) for _ in range(count)]


def _header(data):
    """What a file's header says, by name; its tensors: the name, the sides from the innermost on,
    the type, and where the data are; and where these begin."""
    header = _Header(data)
    _, version, count, keys = header.take("4sIQQ")
    if version != 3:
        raise Unreadable(f"this GGUF is of version {version}")
    about, found = {}, []
    for _ in range(keys):
        name = header.text()
        about[name] = header.value(header.take("I"))
    for _ in range(count):
        name = header.text()
        sides = [header.take("Q") for _ in range(header.take("I"))]
        found.append((name, sides, *header.take("IQ")))
    step = about.get("general.alignment", 32)
    return about, found, -(-header.at // step) * step


def _bytes(sides, kind):
    """The bytes of a tensor, of whole rows of blocks."""
    if number := _NUMBERS.get(kind):
        return torch.Size(sides).numel() * number.itemsize
    if kind not in _FORMATS:
        raise Unreadable(f"this GGUF has weights of a type that is not known: {kind}")
    values, size, _ = _FORMATS[kind]
    return torch.Size(sides).numel() // values * size


def read(path):
    """The tensors of a file by name. Numbers are plain tensors over the mapped file; weights that
    are packed otherwise become numbers when something computes with them."""
    with open(path, "rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
    try:
        about, found, start = _header(data)
    except (struct.error, KeyError, ArithmeticError):
        raise Unreadable(
            "this GGUF's header is cut or damaged. Download the file again"
        ) from None
    if (parts := about.get("split.count", 1)) > 1:
        raise Unreadable(
            f"this GGUF is one of {parts} parts. Join them by llama.cpp's llama-gguf-split --merge"
        )
    end = max((start + at + _bytes(n, kind) for _, n, kind, at in found), default=0)
    if end > len(data):
        there, whole = len(data) / 1e9, end / 1e9
        raise Unreadable(
            f"this GGUF is not whole: {there:.2f} of {whole:.2f} GB are there. Download it again"
        )
    architecture = about.get("general.architecture")
    if architecture == "qwen3vl" and not any("visual." in name for name, *_ in found):
        raise Unreadable(
            "this GGUF's vision tower is in a file of its own. "
            "Take the safetensors file, which has both"
        )
    everything = torch.frombuffer(data, dtype=torch.uint8)
    prefixed = any(name.startswith(_PREFIX) for name, *_ in found)
    tensors = {}
    for name, sides, kind, offset in found:
        if prefixed and not name.startswith(_PREFIX):
            continue
        shape = about.get(f"comfy.gguf.orig_shape.{name}", sides[::-1])
        name = name.removeprefix(_PREFIX)
        for theirs, ours in _PARTS if architecture in _ENCODERS else ():
            if theirs[0] == "." or name.startswith(theirs):
                name = name.replace(theirs, ours)
        first = start + offset
        held = everything[first : first + _bytes(sides, kind)]
        if number := _NUMBERS.get(kind):
            tensors[name] = held.view(number).view(shape)
            continue
        values, size, _ = _FORMATS[kind]
        params = GGUFLayout.Params(
            scale=torch.ones(()),
            orig_dtype=torch.bfloat16,
            orig_shape=tuple(shape),
            kind=kind,
        )
        tensors[name] = comfy.quant_ops.QuantizedTensor(
            held.view(-1, sides[0] // values * size), _LAYOUT, params
        )
    return tensors


class GGUFLayout(QuantizedLayout):
    """Weights in the blocks of a GGUF's type, rows of bytes."""

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        kind: int = 0

    @classmethod
    def quantize(cls, tensor, **_):
        raise NotImplementedError("nothing is written in GGUF's formats here")

    @classmethod
    def dequantize(cls, qdata, params):
        _, size, numbers = _FORMATS[params.kind]
        # In 32 bits, to be rounded once.
        made = numbers(qdata.reshape(-1, size), torch.float32)
        return made.view(params.orig_shape).to(params.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor):
        return (qtensor._qdata,)

    @classmethod
    def state_dict_tensors(cls, qdata, params):
        return {"": qdata}


comfy.quant_ops.register_layout_class(_LAYOUT, GGUFLayout)


def only_the_engine_reads(weight):
    """Whether ComfyUI can make no numbers of a weight."""
    return is_packed(weight) and _FORMATS[weight._params.kind][2] is _not_here


def is_packed(weight):
    return getattr(weight, "_layout_cls", None) == _LAYOUT


class _Packed:
    """A layer whose weight may be packed. Once a node changes that, it is of 16-bit numbers, as
    nothing is packed again."""

    def _load_from_state_dict(self, tensors, prefix, *more):
        name = f"{prefix}weight"
        if not is_packed(tensors.get(name)):
            return super()._load_from_state_dict(tensors, prefix, *more)
        # As it is, and not into memory of the model's own.
        rest = {k: v for k, v in tensors.items() if k != name}
        _, _, missing, _, _ = more
        super()._load_from_state_dict(rest, prefix, *more)
        if name in missing:
            missing.remove(name)
        self.weight = torch.nn.Parameter(tensors[name], requires_grad=False)
        return None

    def convert_weight(self, weight, inplace=False, **_):
        return weight.dequantize() if is_packed(weight) else weight

    def set_weight(
        self, weight, inplace_update=False, seed=None, return_weight=False, **_
    ):
        kind = torch.bfloat16 if is_packed(self.weight) else self.weight.dtype
        weight = comfy.float.stochastic_rounding(weight, kind, seed=seed)
        if return_weight:
            return weight
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        return None


class Operations(comfy.ops.manual_cast):
    """ComfyUI's layers over packed weights."""

    class Linear(_Packed, comfy.ops.manual_cast.Linear):
        pass

    class Embedding(_Packed, comfy.ops.manual_cast.Embedding):
        def forward_comfy_cast_weights(self, input, out_dtype=None):
            weight = self.weight
            if not is_packed(weight) or self.weight_function:
                return super().forward_comfy_cast_weights(input, out_dtype)
            # The rows that a text names, of 150,000.
            rows = weight._qdata[input.flatten().to(weight._qdata.device)].to(
                input.device
            )
            _, size, numbers = _FORMATS[weight._params.kind]
            made = numbers(rows.reshape(-1, size), out_dtype or torch.float32)
            return made.view(*input.shape, weight.shape[1])


# The blocks of each type as numbers: `b` [block][byte].


def _half(b, at, kind):
    return b[:, at : at + 2].contiguous().view(torch.float16).to(kind)


def _nibbles(q):
    """Two codes a byte, all low halves first."""
    return torch.cat([q & 15, q >> 4], dim=-1)


def _bits(q, width):
    """The codes of `width` bits of each byte, from the lowest on, along a new axis before the
    bytes'."""
    shifts = torch.arange(0, 8, width, device=q.device, dtype=torch.uint8)
    return (q[:, None] >> shifts[:, None]) & ((1 << width) - 1)


def _q8_0(b, kind):
    return _half(b, 0, kind) * b[:, 2:].contiguous().view(torch.int8).to(kind)


def _q4(b, kind, fifth=False, offset=False):
    at = 4 if offset else 2
    codes = _nibbles(b[:, at + (4 if fifth else 0) :])
    if fifth:
        high = _bits(b[:, at : at + 4], 1).transpose(1, 2).reshape(-1, 32)
        codes = codes | high << 4
    codes = codes.to(kind)
    if offset:
        return _half(b, 0, kind) * codes + _half(b, 2, kind)
    return _half(b, 0, kind) * (codes - (16 if fifth else 8))


def _q4_k(b, kind, fifth=False):
    s = b[:, 4:16]
    scale = torch.cat([s[:, :4] & 63, s[:, 8:] & 15 | s[:, :4] >> 6 << 4], 1).to(kind)
    least = torch.cat([s[:, 4:8] & 63, s[:, 8:] >> 4 | s[:, 4:8] >> 6 << 4], 1).to(kind)
    codes = b[:, 48 if fifth else 16 :].reshape(-1, 4, 32)
    codes = torch.stack([codes & 15, codes >> 4], 2).view(-1, 8, 32)
    if fifth:
        codes = codes | _bits(b[:, 16:48], 1) << 4
    scale, least = _half(b, 0, kind) * scale, _half(b, 2, kind) * least
    return codes.to(kind) * scale[..., None] - least[..., None]


def _q6_k(b, kind):
    low = b[:, :128].reshape(-1, 2, 1, 64)
    low = torch.cat([low & 15, low >> 4], 2).view(-1, 8, 32)
    high = _bits(b[:, 128:192].reshape(-1, 32), 2).view(-1, 8, 32)
    codes = (low | high << 4).to(kind) - 32
    scale = _half(b, 208, kind) * b[:, 192:208].contiguous().view(torch.int8).to(kind)
    return codes.view(-1, 16, 16) * scale[..., None]


def _twos(q):
    """Codes of two bits of 64 bytes, as Q2_K and Q3_K have them."""
    return _bits(q.reshape(-1, 32), 2).reshape(-1, 16, 16)


def _q3_k(b, kind):
    high = _bits(b[:, :32], 1).reshape(-1, 16, 16)
    codes = (_twos(b[:, 32:96]) | high << 2).to(kind) - 4
    low, more = b[:, 96:104], b[:, 104:108]
    scale = _nibbles(low) | _bits(more, 2).reshape(-1, 16) << 4
    scale = _half(b, 108, kind) * (scale.to(kind) - 32)
    return codes * scale[..., None]


def _q2_k(b, kind):
    scale = _half(b, 80, kind) * (b[:, :16] & 15).to(kind)
    least = _half(b, 82, kind) * (b[:, :16] >> 4).to(kind)
    return _twos(b[:, 16:80]).to(kind) * scale[..., None] - least[..., None]


def _not_here(b, kind):
    raise ValueError(ENGINE_ONLY)


# By GGUF's number of a type: the values and the bytes of a block, and what makes numbers of them.
_FORMATS = {
    2: (32, 18, _q4),
    3: (32, 20, lambda b, kind: _q4(b, kind, offset=True)),
    6: (32, 22, lambda b, kind: _q4(b, kind, fifth=True)),
    7: (32, 24, lambda b, kind: _q4(b, kind, fifth=True, offset=True)),
    8: (32, 34, _q8_0),
    10: (256, 84, _q2_k),
    11: (256, 110, _q3_k),
    12: (256, 144, _q4_k),
    13: (256, 176, lambda b, kind: _q4_k(b, kind, fifth=True)),
    14: (256, 210, _q6_k),
}
# Types that the engine alone makes numbers of.
for _kind, _values, _size in (
    *(
        (16, 256, 66),
        (17, 256, 74),
        (18, 256, 98),
        (19, 256, 50),
        (20, 32, 18),
        (21, 256, 110),
    ),
    *((22, 256, 82), (23, 256, 136), (29, 256, 56), (39, 32, 17), (42, 64, 18)),
):
    _FORMATS[_kind] = _values, _size, _not_here
