"""Read GGUF metadata without mapping or decoding any weight tensors.

The supported tokenizer profiles describe algorithms; vocabulary, merge ranks,
special-token IDs and the chat template always come from the selected GGUF.
"""

from __future__ import annotations

import base64
import contextlib
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from server.chat_format import FLINT

from . import models
from .models import ModelError

# The version of what derived_files makes, in the key of its entries
# (assembly._metadata_key). Change it, to any other text, when that changes: installed
# GGUF models then derive theirs again. Entries of earlier releases have this one.
ADAPTER = "5a8c14119c538ff28483d2c6a103505c172254eff089043744057fea8c697ff3"

# The files derived_files derives from a target GGUF, by assembly path.
DERIVED_FILES = (
    "config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja",
)
# Tekken v15 GGUFs (NemoChonk) derive a Tekken tokenizer instead of a
# Hugging Face transformers one, matching native Mistral checkpoints.
TEKKEN_DERIVED_FILES = (
    "config.json",
    "tokenizer/tekken.json",
)

# The settings shared by Tekken files reconstructed from GGUF and MLX vocabularies.
TEKKEN_MODEL_SETTINGS = {
    "reasoning_effort": {
        "type": "enum",
        "accepts_none": True,
        "default": "high",
        "values": ["low", "high", "max"],
    },
    "json_schema": {
        "type": "json_schema",
        "accepts_none": False,
        "default": None,
    },
}


class Metadata:
    """Bounded little-endian GGUF v3 metadata reader."""

    # The version, tensor and key counts and tensor rank the native reader takes
    # (runtime/model/GgufFile.cpp).
    VERSION = 3
    MAX_FIELDS = 16384
    MAX_DIMENSIONS = 4
    # This reader's own bounds: a header, and one array, a vocabulary or its merges.
    MAX_BYTES = 128 * 1024 * 1024
    MAX_ITEMS = 1_000_000
    # GGUF value types (gguf_type), the scalars' with their struct format.
    STRING = 8
    ARRAY = 9
    SCALAR_FORMATS = {
        0: "B",
        1: "b",
        2: "H",
        3: "h",
        4: "I",
        5: "i",
        6: "f",
        7: "?",
        10: "Q",
        11: "q",
        12: "d",
    }

    def __init__(self, source, *, tensors=False, values=True):
        """Read a local path, or a binary stream its caller closes. tensors also reads
        the tensor table, extents innermost first; values=False only skips the values,
        for a split GGUF's later parts. raw keeps the bytes read."""
        self.values = {}
        self.tensors = {}
        self.extents = {}
        self.offsets = {}
        self.raw = bytearray()
        with (
            Path(source).open("rb")
            if isinstance(source, (str, Path))
            else contextlib.nullcontext(source)
        ) as self.stream:
            if self.read(4) != b"GGUF" or self.scalar("I") != self.VERSION:
                raise ModelError("unsupported GGUF header (expected little-endian v3)")
            tensor_count = self.scalar("Q")
            key_count = self.scalar("Q")
            if key_count > self.MAX_FIELDS or tensor_count > self.MAX_FIELDS:
                raise ModelError("GGUF metadata has too many fields")
            for _ in range(key_count):
                key = self.string()
                if key in self.values:
                    raise ModelError("duplicate GGUF metadata key: " + key)
                if values:
                    self.values[key] = self.value(self.scalar("I"))
                else:
                    self.values[key] = None
                    self.skip(self.scalar("I"))
            for _ in range(tensor_count if tensors else 0):
                name = self.string()
                dimensions = self.scalar("I")
                if dimensions > self.MAX_DIMENSIONS:
                    raise ModelError("invalid GGUF tensor rank: " + name)
                extents = struct.unpack(
                    f"<{dimensions}Q", self.read(dimensions * struct.calcsize("<Q"))
                )
                kind = self.scalar("I")
                offset = self.scalar("Q")  # The payload is never read here.
                if name in self.tensors:
                    raise ModelError("duplicate GGUF tensor: " + name)
                self.tensors[name] = kind
                self.extents[name] = extents
                self.offsets[name] = offset

    def read(self, size):
        if size > self.MAX_BYTES - len(self.raw):
            raise ModelError("GGUF metadata exceeds the size limit")
        data = self.stream.read(size)
        if len(data) != size:
            raise ModelError("truncated GGUF metadata")
        self.raw += data
        return data

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.read(struct.calcsize("<" + fmt)))[0]

    def string(self):
        try:
            return self.read(self.scalar("Q")).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ModelError("invalid UTF-8 in GGUF metadata") from error

    def value(self, value_type):
        if value_type == self.STRING:
            return self.string()
        if value_type == self.ARRAY:
            element, count = self.array()
            return [self.value(element) for _ in range(count)]
        if value_type not in self.SCALAR_FORMATS:
            raise ModelError("unknown GGUF metadata type")
        return self.scalar(self.SCALAR_FORMATS[value_type])

    def skip(self, value_type, count=1):
        """Read past count values of value_type without decoding them."""
        if value_type == self.ARRAY:
            self.skip(*self.array())
        elif value_type == self.STRING:
            for _ in range(count):
                self.read(self.scalar("Q"))
        elif value_type in self.SCALAR_FORMATS:
            self.read(count * struct.calcsize("<" + self.SCALAR_FORMATS[value_type]))
        else:
            raise ModelError("unknown GGUF metadata type")

    def array(self):
        """An array's element type, a scalar or a string, and count."""
        element, count = self.scalar("I"), self.scalar("Q")
        if element not in (*self.SCALAR_FORMATS, self.STRING) or count > self.MAX_ITEMS:
            raise ModelError("unsupported or oversized GGUF metadata array")
        return element, count

    def require(self, key, kind):
        value = self.values.get(key)
        if type(value) is not kind:
            raise ModelError("missing or invalid GGUF metadata: " + key)
        return value

    def positive(self, key):
        value = self.require(key, int)
        if value <= 0:
            raise ModelError("GGUF metadata must be positive: " + key)
        return value


# Qwen2's pattern with combining marks among its letters.
QWEN35_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Digits in runs of up to three, runs of Han and kana, then o200k's pattern, as Flint's
# own tokenizer.json has them.
FLINT_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
# o200k's pattern alone.
INKLING2_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Each profile (tokenizer.ggml.pre) -> its patterns, in order; whether text is
# NFC-normalized first; and whether its BPE takes a piece the vocabulary holds whole
# before any merge (ignore_merges). llama4 is the converter's label of any o200k
# tokenizer; only Muse Glimmer's, whose merges make every piece, reads the same by it.
TOKENIZER_PROFILES = {
    "qwen35": ((QWEN35_PATTERN,), True, False),
    "qwen4": ((QWEN35_PATTERN,), False, True),
    "flint": (FLINT_PATTERNS, False, False),
    "inkling2": ((INKLING2_PATTERN,), False, True),
    "llama4": ((INKLING2_PATTERN,), False, False),
}
# The token types (llama_token_type) of a byte-level BPE vocabulary.
NORMAL_TOKEN = 1
CONTROL_TOKEN = 3
USER_DEFINED_TOKEN = 4
UNUSED_TOKEN = 5


def derived_files(target, vision=None):
    """DERIVED_FILES' contents, from a target GGUF and its vision projector."""
    metadata = Metadata(target)
    # A projector's tensors state sizes its metadata does not.
    config = model_config(
        metadata, None if vision is None else Metadata(vision, tensors=True)
    )
    return {"config.json": models.json_bytes(config), **tokenizer_files(metadata)}


# The tekken-num3 profile: Mistral's Tekken v15 regex (digit runs of 1-3
# grouped from the right, matching tekken.json's pattern).
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TEKKEN_SPECIAL_TOKENS = 1000
TEKKEN_REQUIRED_CONTROLS = {
    0: "<unk>",
    1: "<s>",
    2: "</s>",
    3: "[INST]",
    4: "[/INST]",
    5: "[AVAILABLE_TOOLS]",
    9: "[TOOL_CALLS]",
    10: "[IMG]",
    12: "[IMG_BREAK]",
    13: "[IMG_END]",
    32: "[ARGS]",
    34: "[THINK]",
    35: "[/THINK]",
}


def _gpt2_unicode_to_byte():
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    codes = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, codes, strict=True)}


_GPT2_UNICODE_TO_BYTE = _gpt2_unicode_to_byte()


def tekken_files(metadata):
    """Reconstruct Tekken v15's tekken.json from a tekken-num3 GGUF's token
    table so mistral-common encodes prompts and grammars identically to native
    Mistral checkpoints."""
    tokens = metadata.require("tokenizer.ggml.tokens", list)
    types = metadata.require("tokenizer.ggml.token_type", list)
    if (
        len(tokens) <= TEKKEN_SPECIAL_TOKENS
        or len(types) != len(tokens)
        or not all(isinstance(t, str) and t for t in tokens)
        or len(set(tokens)) != len(tokens)
        or any(t != CONTROL_TOKEN for t in types[:TEKKEN_SPECIAL_TOKENS])
        or any(t != NORMAL_TOKEN for t in types[TEKKEN_SPECIAL_TOKENS:])
    ):
        raise ModelError("invalid or unsupported Tekken GGUF vocabulary")
    if (
        metadata.require("tokenizer.ggml.bos_token_id", int) != 1
        or metadata.require("tokenizer.ggml.eos_token_id", int) != 2
        or metadata.values.get("tokenizer.ggml.unknown_token_id", 0) != 0
        or metadata.values.get("tokenizer.ggml.add_eos_token", False) is not False
    ):
        raise ModelError("unsupported Tekken GGUF special token settings")
    return {"tokenizer/tekken.json": tekken_bytes(tokens)}


def tekken_bytes(tokens):
    """Build the v15 tokenizer from a byte-level BPE vocabulary in ID order."""
    for index, expected in TEKKEN_REQUIRED_CONTROLS.items():
        if tokens[index] != expected:
            raise ModelError(f"unexpected Tekken control token at {index}")
    special = [
        {
            "rank": index,
            "token_str": tokens[index],
            "is_control": tokens[index] not in ("[THINK]", "[/THINK]"),
        }
        for index in range(TEKKEN_SPECIAL_TOKENS)
    ]
    vocab = []
    decode_byte = _GPT2_UNICODE_TO_BYTE
    try:
        for rank, token in enumerate(tokens[TEKKEN_SPECIAL_TOKENS:]):
            raw = bytes(decode_byte[ch] for ch in token)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = None
            vocab.append(
                {
                    "rank": rank,
                    "token_bytes": base64.b64encode(raw).decode("ascii"),
                    "token_str": text,
                }
            )
    except KeyError as error:
        raise ModelError("Tekken token is not valid GPT-2 byte-level BPE") from error
    tekken = {
        "config": {
            "pattern": TEKKEN_NUM3_PATTERN,
            "num_vocab_tokens": len(tokens),
            "default_vocab_size": len(tokens),
            "default_num_special_tokens": TEKKEN_SPECIAL_TOKENS,
            "version": "v15",
        },
        "vocab": vocab,
        "special_tokens": special,
        "image": {
            "image_patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        },
        "model_settings_builder": TEKKEN_MODEL_SETTINGS,
    }
    return models.json_bytes(tekken)


def tokenizer_files(metadata):
    model_kind = metadata.require("tokenizer.ggml.model", str)
    pre = metadata.require("tokenizer.ggml.pre", str)
    if model_kind == "gpt2" and pre == "tekken-num3":
        return tekken_files(metadata)
    from tokenizers import (
        AddedToken,
        Regex,
        Tokenizer,
        decoders,
        normalizers,
        pre_tokenizers,
        processors,
    )
    from tokenizers import models as token_models

    if (
        model_kind != "gpt2"
        or (profile := TOKENIZER_PROFILES.get(pre)) is None
        # Another family's would lose its own profile under llama4.
        or (
            pre == "llama4"
            and metadata.values.get("general.architecture") != "muse-glimmer"
        )
    ):
        raise ModelError(
            "unsupported GGUF tokenizer profile; expected gpt2/"
            + " or gpt2/".join((*TOKENIZER_PROFILES, "tekken-num3"))
        )
    patterns, nfc, ignore_merges = profile
    tokens = metadata.require("tokenizer.ggml.tokens", list)
    types = metadata.require("tokenizer.ggml.token_type", list)
    merges = metadata.require("tokenizer.ggml.merges", list)
    if (
        not tokens
        or not all(isinstance(t, str) and t for t in tokens)
        or len(set(tokens)) != len(tokens)
        or len(types) != len(tokens)
        or any(
            type(t) is not int
            or t not in (NORMAL_TOKEN, CONTROL_TOKEN, USER_DEFINED_TOKEN, UNUSED_TOKEN)
            for t in types
        )
    ):
        raise ModelError("invalid or unsupported GGUF tokenizer vocabulary")
    if not set(pre_tokenizers.ByteLevel.alphabet()) <= set(tokens):
        raise ModelError("GGUF byte-level tokenizer is missing byte tokens")
    pairs = []
    for merge in merges:
        if not isinstance(merge, str) or len(parts := merge.split(" ")) != 2:
            raise ModelError("invalid GGUF BPE merge")
        pairs.append(tuple(parts))
    key = "tokenizer.ggml.add_eos_token"
    if metadata.values.get(key, False) is not False:
        raise ModelError("GGUF automatic EOS insertion is unsupported: " + key)
    key = "tokenizer.ggml.add_bos_token"
    add_bos = metadata.values.get(key, False)
    if type(add_bos) is not bool:
        raise ModelError("invalid GGUF metadata: " + key)
    try:
        backend = Tokenizer(
            token_models.BPE(
                {t: i for i, t in enumerate(tokens)},
                pairs,
                ignore_merges=ignore_merges,
            )
        )
    except Exception as error:
        raise ModelError("invalid GGUF BPE vocabulary or merges") from error
    if nfc:
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            *(
                pre_tokenizers.Split(Regex(pattern), behavior="isolated")
                for pattern in patterns
            ),
            pre_tokenizers.ByteLevel(
                add_prefix_space=False, use_regex=False, trim_offsets=False
            ),
        ]
    )
    template = metadata.require("tokenizer.chat_template", str)
    if not template.strip():
        raise ModelError("GGUF chat template is empty")
    if add_bos:
        # The server encodes a rendered chat without the special tokens, so its template
        # must write the BOS, by name: Flint's holds the text only to strip it.
        bos = special_token(metadata, "bos")
        if "bos_token" not in template:
            raise ModelError(
                "GGUF header inserts its BOS (tokenizer.ggml.add_bos_token) and "
                "its chat template does not name bos_token"
            )
        # Named `bos`, as the post-processor reads a name up to a space or a colon.
        backend.post_processor = processors.TemplateProcessing(
            single="bos:0 $A:0",
            special_tokens=[{"id": "bos", "ids": [bos], "tokens": [tokens[bos]]}],
        )
    else:
        backend.post_processor = processors.ByteLevel(
            add_prefix_space=False, use_regex=False, trim_offsets=False
        )
    backend.decoder = decoders.ByteLevel()
    # Each added token's index -> whether it is special.
    added = {
        index: kind == CONTROL_TOKEN
        for index, kind in enumerate(types)
        if kind in (CONTROL_TOKEN, USER_DEFINED_TOKEN)
    }
    backend.add_tokens(
        [
            AddedToken(tokens[index], normalized=False, special=is_special)
            for index, is_special in added.items()
        ]
    )

    def special_text(name, *, optional=False):
        index = special_token(metadata, name, optional=optional)
        return None if index is None else tokens[index]

    config = {
        "tokenizer_class": "TokenizersBackend",
        "model_max_length": metadata.positive(
            text_architecture(metadata) + ".context_length"
        ),
        "clean_up_tokenization_spaces": False,
        "bos_token": special_text("bos", optional=True),
        "eos_token": special_text("eos"),
        "pad_token": special_text("padding", optional=True),
        "added_tokens_decoder": {
            str(index): {
                "content": tokens[index],
                "special": is_special,
                "normalized": False,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
            }
            for index, is_special in added.items()
        },
    }
    return {
        "tokenizer/tokenizer.json": backend.to_str().encode(),
        "tokenizer/tokenizer_config.json": models.json_bytes(config),
        "tokenizer/chat_template.jinja": template.encode(),
    }


def special_token(metadata, name, *, optional=False):
    """The ID the header gives its special token `name`, a control token; None for an
    optional one it does not state."""
    key = "tokenizer.ggml." + name + "_token_id"
    if optional and key not in metadata.values:
        return None
    index = metadata.require(key, int)
    types = metadata.require("tokenizer.ggml.token_type", list)
    if not 0 <= index < len(types) or types[index] != CONTROL_TOKEN:
        raise ModelError("invalid GGUF special token: " + key)
    return index


def text_architecture(metadata):
    arch = metadata.require("general.architecture", str)
    if arch not in ARCHITECTURES:
        raise ModelError("unsupported GGUF model architecture: " + arch)
    return arch


def model_config(metadata, vision=None):
    """The configuration of the target metadata describes, in the keys and the shape of
    its family's own config.json."""
    arch = text_architecture(metadata)
    architecture = ARCHITECTURES[arch]
    fields = {
        "hidden_size": "embedding_length",
        "max_position_embeddings": "context_length",
        "num_attention_heads": "attention.head_count",
        "head_dim": "attention.key_length",
    }
    if not architecture.per_layer_kv:
        fields["num_key_value_heads"] = "attention.head_count_kv"
    if architecture.moe:
        # A pruned release keeps fewer than its family.
        fields["num_experts"] = "expert_count"
    text = {name: layer_size(metadata, arch, key) for name, key in fields.items()}
    text.update(
        num_hidden_layers=loaded_layers(metadata, arch),
        model_type=architecture.model_type,
        vocab_size=len(metadata.require("tokenizer.ggml.tokens", list)),
    )
    if architecture.text_config is not None:
        text.update(architecture.text_config(metadata, arch))
    if architecture.flat:
        return text
    config = {
        "model_type": architecture.model_type.removesuffix("_text"),
        "text_config": text,
    }
    if vision is not None:
        config["vision_config"] = vision_config(vision)
        config.update(projector_config(vision))
    return config


def loaded_layers(metadata, arch):
    """The target's layer count without its MTP layers, which are never loaded."""
    layers = metadata.positive(arch + ".block_count")
    mtp = metadata.values.get(arch + ".nextn_predict_layers", 0)
    if type(mtp) is not int or not 0 <= mtp < layers:
        raise ModelError("invalid GGUF MTP layer count")
    return layers - mtp


def dense_layers(metadata, arch):
    """The leading layers of a MoE target whose FFN is dense."""
    if not ARCHITECTURES[arch].leading_dense:
        return 0
    key = arch + ".leading_dense_block_count"
    dense = metadata.require(key, int)
    if not 0 <= dense < loaded_layers(metadata, arch):
        raise ModelError("invalid GGUF metadata: " + key)
    return dense


def layer_pattern(metadata, arch, name):
    """A boolean per loaded layer, the header's array `name`."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    if (
        type(values) is not list
        or len(values) != loaded_layers(metadata, arch)
        or any(type(value) is not bool for value in values)
    ):
        raise ModelError("missing or invalid GGUF metadata: " + key)
    return values


def layer_size(metadata, arch, name, layers=None):
    """The positive size at the header's `name`, stated once or per loaded layer: the
    one value that `layers`, by default all, share."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    if type(values) is not list:
        return metadata.positive(key)
    count = loaded_layers(metadata, arch)
    shared = set()
    if len(values) == count:
        chosen = range(count) if layers is None else layers
        shared = {values[layer] for layer in chosen}
    if len(shared) != 1 or type(size := shared.pop()) is not int or size <= 0:
        raise ModelError("invalid GGUF metadata: " + key)
    return size


def real(metadata, key):
    """The header's float32 at key as its shortest decimal, the value a release's
    config.json states (1e-06, not 9.999999974752427e-07); a float64 as it is."""
    value = metadata.require(key, float)
    for digits in range(1, 10):
        shortest = float(f"{value:.{digits}g}")
        try:
            single = struct.unpack("<f", struct.pack("<f", shortest))[0]
        except OverflowError:
            continue  # past the largest float32, as 3.403e+38 is, rounded up
        if single == value:
            return shortest
    return value


# llama_expert_gating_func_type -> router_score_function.
EXPERT_GATING_FUNCTIONS = {1: "softmax", 2: "sigmoid"}


# The tokens that end a turn, which a header may leave out.
STOP_TOKENS_KEY = "tokenizer.ggml.eog_token_ids"


def stated_stop_tokens(metadata):
    """The header's STOP_TOKENS_KEY; None where it states no list."""
    if STOP_TOKENS_KEY not in metadata.values:
        return None
    stops = metadata.values[STOP_TOKENS_KEY]
    if (
        type(stops) is not list
        or not stops
        or any(type(token) is not int for token in stops)
    ):
        raise ModelError("invalid GGUF metadata: " + STOP_TOKENS_KEY)
    return stops


def flint_stop_tokens(metadata):
    """The tokens that end a Flint turn: the header's list, else the IDs of
    FLINT.stop_tokens, one of them its EOS, as not every publisher states the list."""
    stops = stated_stop_tokens(metadata)
    if stops is not None:
        return stops
    tokens = metadata.require("tokenizer.ggml.tokens", list)
    types = metadata.require("tokenizer.ggml.token_type", list)
    stops = []
    for text in FLINT.stop_tokens:
        found = [index for index, token in enumerate(tokens) if token == text]
        if (
            len(found) != 1
            or len(types) != len(tokens)
            or types[found[0]] != CONTROL_TOKEN
        ):
            raise ModelError(
                f"GGUF metadata states no {STOP_TOKENS_KEY}, and its vocabulary does "
                f"not hold {text} once as a control token"
            )
        stops += found
    if metadata.require("tokenizer.ggml.eos_token_id", int) not in stops:
        raise ModelError(
            f"GGUF metadata states no {STOP_TOKENS_KEY}, and its EOS is none of "
            "Flint's stop tokens"
        )
    return stops


def flint_text_config(metadata, arch):
    """What Flint's config.json states beyond the sizes every architecture's does. The
    engine's model check holds each to the family's, as for the families below."""
    gating = metadata.require(arch + ".expert_gating_func", int)
    if gating not in EXPERT_GATING_FUNCTIONS:
        raise ModelError(f"unsupported GGUF expert gating function: {gating}")
    stops = flint_stop_tokens(metadata)
    sliding = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    rotated = layer_pattern(metadata, arch, "attention.rope_pattern")
    return {
        "intermediate_size": metadata.positive(arch + ".feed_forward_length"),
        "moe_intermediate_size": metadata.positive(
            arch + ".expert_feed_forward_length"
        ),
        "shared_expert_intermediate_size": metadata.positive(
            arch + ".expert_shared_feed_forward_length"
        ),
        "num_experts_per_tok": metadata.positive(arch + ".expert_used_count"),
        "norm_topk_prob": metadata.require(arch + ".expert_weights_norm", bool),
        "router_score_function": EXPERT_GATING_FUNCTIONS[gating],
        "mlp_only_layers": list(range(dense_layers(metadata, arch))),
        "sliding_window": metadata.positive(arch + ".attention.sliding_window"),
        "layer_types": [
            "sliding_attention" if slides else "full_attention" for slides in sliding
        ],
        "no_rope_layer_indices": [
            layer for layer, rotates in enumerate(rotated) if not rotates
        ],
        "eos_token_id": stops,
    }


# The loop's first layer, the layer past its last and its passes in each of Inkling 2's
# GGUF layouts: llama.cpp's, and Unsloth's own (inkling2), whose layer counts and arrays
# are per layer application, the loop's layers once a pass.
INKLING2_LOOP_KEYS = {
    "inkling2_loop": ("loop.start", "loop.end", "loop.count"),
    "inkling2": ("loop.core_start", "loop.core_end", "num_loops"),
}


def inkling2_text_config(metadata, arch):
    """What Inkling 2's text_config states beyond the sizes every architecture's does,
    from its header of either layout (INKLING2_LOOP_KEYS)."""

    def key(name):
        return f"{arch}.{name}"

    tokens = len(metadata.require("tokenizer.ggml.tokens", list))
    unpadded = metadata.positive(key("vocab_size_unpadded"))
    if unpadded != tokens:
        raise ModelError("invalid GGUF metadata: " + key("vocab_size_unpadded"))
    padded = metadata.positive(key("vocab_size"))
    if padded < unpadded:
        raise ModelError("invalid GGUF metadata: " + key("vocab_size"))
    # Layers [core_start, core_end) run num_passes times.
    start_key, end_key, passes_key = INKLING2_LOOP_KEYS[arch]
    start = metadata.require(key(start_key), int)
    end = metadata.positive(key(end_key))
    passes = metadata.positive(key(passes_key))
    applications = loaded_layers(metadata, arch)
    # Unsloth's layout counts the applications past the loop's first pass too.
    repeated = (passes - 1) * (end - start) if arch == "inkling2" else 0
    layers = applications - repeated
    if not 0 <= start < end <= layers:
        raise ModelError(f"invalid GGUF metadata: {key(start_key)}, {key(end_key)}")

    def application(layer):
        """A weight layer's first application in the header's arrays."""
        return layer + repeated if layer >= end else layer

    pattern = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    sliding = [layer for layer in range(layers) if pattern[application(layer)]]
    sliding_applications = [application(layer) for layer in sliding]
    return {
        "num_hidden_layers": layers,
        "model_max_length": metadata.positive(key("context_length")),
        "vocab_size": padded,
        "unpadded_vocab_size": unpadded,
        "d_rel": metadata.positive(key("attention.relative_length")),
        "rel_extent": metadata.positive(key("attention.relative_extent")),
        "log_scaling_n_floor": metadata.positive(key("attention.log_scale_floor")),
        "log_scaling_alpha": real(metadata, key("attention.log_scale_alpha")),
        "rms_norm_eps": real(metadata, key("attention.layer_norm_rms_epsilon")),
        "qk_l2_clip_threshold": real(metadata, key("attention.qk_clip")),
        "rel_l2_clip_threshold": real(metadata, key("attention.relative_clip")),
        "local_layer_ids": sliding,
        "sliding_window_size": metadata.positive(key("attention.sliding_window")),
        "swa_head_dim": metadata.positive(key("attention.key_length_swa")),
        "swa_num_attention_heads": layer_size(
            metadata, arch, "attention.head_count", sliding_applications
        ),
        "swa_num_key_value_heads": layer_size(
            metadata, arch, "attention.head_count_kv", sliding_applications
        ),
        "sconv_kernel_size": metadata.positive(key("shortconv.l_cache")),
        "n_layers_per_attn_res_block": metadata.positive(key("attn_res.block_size")),
        "final_logit_softcapping": real(metadata, key("final_logit_softcapping")),
        "n_routed_experts": metadata.positive(key("expert_count")),
        "num_experts_per_tok": metadata.positive(key("expert_used_count")),
        # Every FFN is a MoE: the release's intermediate_size is an expert's.
        "intermediate_size": metadata.positive(key("expert_feed_forward_length")),
        "mlp_gate_softcap": real(metadata, key("activation.situ_beta")),
        "mlp_up_softcap": real(metadata, key("activation.situ_linear_beta")),
        "route_scale": real(metadata, key("expert_weights_scale")),
        "loop_config": {
            "core_start": start,
            "core_end": end,
            "num_passes": passes,
            "gate_rank": metadata.positive(key("loop.gate_rank")),
            "is_varloop": arch != "inkling2"
            and metadata.require(key("loop.varying"), bool),
        },
        "eos_token_id": metadata.require("tokenizer.ggml.eos_token_id", int),
    }


def muse_glimmer_text_config(metadata, arch):
    """What Muse Glimmer's text_config states beyond the sizes every architecture's
    does, and the tokens that end a turn: the header's list, else its EOS and EOT."""
    sliding = layer_pattern(metadata, arch, "attention.sliding_window_pattern")
    stops = stated_stop_tokens(metadata)
    if stops is None:
        stops = [special_token(metadata, name) for name in ("eos", "eot")]
    return {
        "intermediate_size": metadata.positive(arch + ".feed_forward_length"),
        "rms_norm_eps": real(metadata, arch + ".attention.layer_norm_rms_epsilon"),
        "sliding_window": metadata.positive(arch + ".attention.sliding_window"),
        "layer_types": [
            "sliding_attention" if slides else "full_attention" for slides in sliding
        ],
        "output_multiplier": real(metadata, arch + ".logit_scale"),
        "final_logit_softcapping": real(metadata, arch + ".final_logit_softcapping"),
        "eos_token_id": stops,
    }


# The projector types of the towers Splash loads (ModelFamily.projector_type). An
# earlier muse-glimmer does not load: its header cannot tell 1.0's tower from 1.5's, and
# its patch embedding, two frames' summed, holds values BF16 does not.
QWEN_PROJECTOR = "qwen3vl_merger"
INKLING_PROJECTOR = "inkling2v"
PIXTRAL_PROJECTOR = "pixtral"
MUSE_GLIMMER_PROJECTOR = "muse-glimmer-1.5"


def projector_type(vision):
    """The clip projector type of a vision GGUF, by Qwen's key or Inkling's."""
    if vision.require("general.architecture", str) != "clip":
        raise ModelError("unsupported GGUF vision architecture")
    kind = vision.values.get("clip.projector_type")
    return kind if kind is not None else vision.values.get("clip.vision.projector_type")


def inkling_vision_config(vision):
    """Inkling 2's vision_config as its config.json states it, from its projector."""
    fields = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "text_hidden_size": "projection_dim",
        "native_patch_size": "patch_size",
        "adapter_merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    image_size = vision.positive("clip.vision.image_size")
    if image_size % result["native_patch_size"]:
        raise ModelError("invalid GGUF vision position grid")
    projection = vision.extents.get("mm.1.weight")
    if projection is None or len(projection) != 2:
        raise ModelError("the inkling2v projector has no mm.1.weight")
    result.update(
        model_type="inkling2_vision",
        mlp_ratio=vision.positive("clip.vision.feed_forward_length")
        / result["hidden_size"],
        posemb_grid_size=image_size // result["native_patch_size"],
        projection_hidden_dim=projection[1],
        projector_bias="mm.1.bias" in vision.tensors,
        layer_norm_eps=real(vision, "clip.vision.attention.layer_norm_epsilon"),
    )
    return result


def _per_layer_nonnegative(metadata, arch, name):
    """A nonnegative int per loaded layer, plus the indices where it is
    positive and the shared positive size across them."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    count = loaded_layers(metadata, arch)
    if (
        type(values) is not list
        or len(values) != count
        or any(type(v) is not int or v < 0 for v in values)
    ):
        raise ModelError("missing or invalid GGUF metadata: " + key)
    active = [i for i, v in enumerate(values) if v > 0]
    sizes = {values[i] for i in active}
    if not active or len(sizes) != 1:
        raise ModelError("invalid GGUF metadata: " + key)
    return active, sizes.pop()


def nemochonk_text_config(metadata, arch):
    """NemoChonk Nano's hybrid GDP + Sparse Attention + Latent MoE geometry
    from its GGUF header."""

    def key(name):
        return f"{arch}.{name}"

    gating = metadata.require(key("expert_gating_func"), int)
    if gating not in EXPERT_GATING_FUNCTIONS:
        raise ModelError(f"unsupported GGUF expert gating function: {gating}")
    attention_layers, kv_heads = _per_layer_nonnegative(
        metadata, arch, "attention.head_count_kv"
    )
    dense_layer_ids, dense_ff = _per_layer_nonnegative(
        metadata, arch, "feed_forward_length"
    )
    moe_layer_ids, moe_ff = _per_layer_nonnegative(
        metadata, arch, "expert_feed_forward_length"
    )
    return {
        "num_key_value_heads": kv_heads,
        "value_head_dim": metadata.positive(key("attention.value_length")),
        "attention_layers": attention_layers,
        "dense_layers": dense_layer_ids,
        "moe_layers": moe_layer_ids,
        "intermediate_size": dense_ff,
        "moe_intermediate_size": moe_ff,
        "moe_latent_size": metadata.positive(key("moe_latent_size")),
        "num_experts_per_tok": metadata.positive(key("expert_used_count")),
        "num_shared_experts": metadata.positive(key("expert_shared_count")),
        "routed_scale": real(metadata, key("expert_weights_scale")),
        "norm_topk_prob": metadata.require(key("expert_weights_norm"), bool),
        "router_score_function": EXPERT_GATING_FUNCTIONS[gating],
        "hyper_connections": metadata.positive(key("hyper_connection.count")),
        "rms_norm_eps": real(metadata, key("attention.layer_norm_rms_epsilon")),
        "ssm_conv_kernel": metadata.positive(key("ssm.conv_kernel")),
        "ssm_group_count": metadata.positive(key("ssm.group_count")),
        "ssm_state_size": metadata.positive(key("ssm.state_size")),
        "ssm_time_step_rank": metadata.positive(key("ssm.time_step_rank")),
        "ssm_inner_size": metadata.positive(key("ssm.inner_size")),
        "indexer_head_count": metadata.positive(key("attention.indexer.head_count")),
        "indexer_key_length": metadata.positive(key("attention.indexer.key_length")),
        "indexer_top_k": metadata.positive(key("attention.indexer.top_k")),
        "eos_token_id": metadata.require("tokenizer.ggml.eos_token_id", int),
    }


def pixtral_vision_config(vision):
    """Pixtral's vision_config from a clip/pixtral mmproj GGUF header."""
    if vision.require("clip.use_silu", bool) is not True:
        raise ModelError("unsupported Pixtral GGUF activation")
    patch = vision.positive("clip.vision.patch_size")
    image_size = vision.positive("clip.vision.image_size")
    if image_size % patch:
        raise ModelError("invalid GGUF vision position grid")
    return {
        "model_type": "pixtral",
        "num_hidden_layers": vision.positive("clip.vision.block_count"),
        "hidden_size": vision.positive("clip.vision.embedding_length"),
        "num_attention_heads": vision.positive("clip.vision.attention.head_count"),
        "intermediate_size": vision.positive("clip.vision.feed_forward_length"),
        "projection_dim": vision.positive("clip.vision.projection_dim"),
        "patch_size": patch,
        "spatial_merge_size": vision.positive("clip.vision.spatial_merge_size"),
        "image_size": image_size,
        "rope_theta": real(vision, "clip.rope.freq_base"),
        "rms_norm_eps": real(vision, "clip.vision.attention.layer_norm_epsilon"),
    }


def muse_glimmer_vision_config(vision):
    """Muse Glimmer 1.5's vision_config as its config.json states it: its sizes from the
    projector's header, the rest as the projector's type fixes it."""
    fields = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "intermediate_size": "feed_forward_length",
        "patch_size": "patch_size",
        "merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    table = vision.extents.get("v.position_embd.weight")
    side = math.isqrt(table[1]) if table is not None and len(table) == 2 else 0
    if (
        not side
        or side * side != table[1]
        or vision.positive("clip.vision.image_size")
        != side * result["patch_size"] * result["merge_size"]
    ):
        raise ModelError("invalid GGUF vision position grid")
    if not {"v.patch_embd.weight", "v.patch_embd.weight.1"} <= vision.tensors.keys():
        raise ModelError(
            "the muse-glimmer-1.5 projector has no patch embedding of two frames"
        )
    # The type fixes GELU: some converters leave the key out.
    if vision.values.get("clip.use_gelu", True) is not True:
        raise ModelError("unsupported GGUF vision architecture")
    layers = result["num_hidden_layers"]
    result.update(
        model_type="muse_glimmer_vision",
        hidden_act="gelu",
        layer_norm_eps=real(vision, "clip.vision.attention.layer_norm_epsilon"),
        pos_emb_height=side,
        pos_emb_width=side,
        max_position_embeddings=side * side,
        patch_temporal=2,
        layer_types=[
            "full_attention"
            if (layer + 1) % 4 == 0 or layer == layers - 1
            else "window_attention"
            for layer in range(layers)
        ],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        use_ij_pos_encoding=True,
        video_compression_ratio=4,
    )
    return result


def projector_config(vision):
    """The keys Muse Glimmer 1.5's config.json states of its adapter beside its
    vision_config; none for another projector's."""
    if projector_type(vision) != MUSE_GLIMMER_PROJECTOR:
        return {}
    adapter = vision.extents.get("mm.0.weight")
    if adapter is None or len(adapter) != 2:
        raise ModelError("the muse-glimmer-1.5 projector has no mm.0.weight")
    return {
        "out_hidden_size": adapter[0],
        "projector_hidden_size": adapter[1],
        "projector_hidden_act": "gelu",
    }


def vision_config(vision):
    kind = projector_type(vision)
    if kind == INKLING_PROJECTOR:
        return inkling_vision_config(vision)
    if kind == PIXTRAL_PROJECTOR:
        return pixtral_vision_config(vision)
    if kind == MUSE_GLIMMER_PROJECTOR:
        return muse_glimmer_vision_config(vision)
    if kind != QWEN_PROJECTOR or vision.require("clip.use_gelu", bool) is not True:
        raise ModelError("unsupported GGUF vision architecture")
    fields = {
        "depth": "block_count",
        "hidden_size": "embedding_length",
        "num_heads": "attention.head_count",
        "intermediate_size": "feed_forward_length",
        "out_hidden_size": "projection_dim",
        "patch_size": "patch_size",
        "spatial_merge_size": "spatial_merge_size",
    }
    result = {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    }
    image_size = vision.positive("clip.vision.image_size")
    if image_size % result["patch_size"]:
        raise ModelError("invalid GGUF vision position grid")
    if any(vision.require("clip.vision.is_deepstack_layers", list)):
        raise ModelError("GGUF vision deepstack layers are unsupported")
    # What qwen3vl_merger fixes; the native loader checks every tensor's shape.
    result.update(
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=(image_size // result["patch_size"]) ** 2,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[],
    )
    return result


def processor_config(vision):
    """How the projector's tower takes images."""
    config = vision_config(vision)
    if config.get("model_type") == "inkling2_vision":
        patch, temporal = config["native_patch_size"], {}
        merge = config["adapter_merge_size"]
    elif config.get("model_type") == "pixtral":
        patch, merge, temporal = config["patch_size"], config["spatial_merge_size"], {}
    elif config.get("model_type") == "muse_glimmer_vision":
        patch, merge = config["patch_size"], config["merge_size"]
        temporal = {"temporal_patch_size": config["patch_temporal"]}
    else:
        patch, merge = config["patch_size"], config["spatial_merge_size"]
        temporal = {"temporal_patch_size": config["temporal_patch_size"]}
    return {
        "patch_size": patch,
        **temporal,
        "merge_size": merge,
        "image_mean": vision.require("clip.vision.image_mean", list),
        "image_std": vision.require("clip.vision.image_std", list),
    }


# ggml_type -> its name, for refusals: not which types the engine loads.
TENSOR_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
    39: "MXFP4",
    40: "NVFP4",
    42: "Q2_0",
    142: "PQ2_0",
}


@dataclass(frozen=True)
class Architecture:
    """A GGUF text architecture Splash serves, as model_config derives its
    configuration."""

    # The model_type of its text configuration.
    model_type: str
    moe: bool
    # Whether a MoE target's leading layers are dense (dense_layers).
    leading_dense: bool = False
    # (metadata, architecture) -> the text configuration's keys beyond the common sizes.
    text_config: Callable | None = None
    # Whether config.json holds those keys at its top, not under text_config.
    flat: bool = False
    # Whether attention.head_count_kv is a per-layer array with zeros on
    # non-attention layers, decoded by text_config instead of layer_size.
    per_layer_kv: bool = False


# The GGUF text architectures Splash serves, by general.architecture.
ARCHITECTURES = {
    "qwen35": Architecture("qwen3_5_text", moe=False),
    "qwen35moe": Architecture("qwen3_5_moe_text", moe=True),
    "qwen4exp": Architecture("qwen4_exp_text", moe=True),
    "flint": Architecture(
        "flint",
        moe=True,
        leading_dense=True,
        text_config=flint_text_config,
        flat=True,
    ),
    "inkling2_loop": Architecture(
        "inkling2_loop_text", moe=True, text_config=inkling2_text_config
    ),
    "inkling2": Architecture(
        "inkling2_loop_text", moe=True, text_config=inkling2_text_config
    ),
    "nemochonk": Architecture(
        "nemochonk",
        moe=True,
        text_config=nemochonk_text_config,
        per_layer_kv=True,
    ),
    "muse-glimmer": Architecture(
        "muse_glimmer_text", moe=False, text_config=muse_glimmer_text_config
    ),
}
