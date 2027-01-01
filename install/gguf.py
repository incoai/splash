"""Read GGUF metadata without mapping or decoding any weight tensors.

The supported tokenizer profiles describe algorithms; vocabulary, merge ranks,
special-token IDs and the chat template always come from the selected GGUF.
"""

from __future__ import annotations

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
# Tekken's: o200k's without contractions, a run of digits split by threes from its right.
TEKKEN_NUM3_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Each profile (tokenizer.ggml.pre) -> its patterns, in order; whether text is
# NFC-normalized first; and whether its BPE takes a piece the vocabulary holds whole
# before any merge (ignore_merges). llama4 is the converter's label of any o200k
# tokenizer; only Muse Glimmer's, whose merges make every piece, reads the same by it.
# The joyai-llm profile, as DeepSeek-V4.1's tokenizer.json splits text before
# its byte-level BPE, without a normalizer: digits in runs of up to three, runs of Han, hiragana
# and katakana, then DeepSeek's pattern.
DEEPSEEK_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"
    r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)
TOKENIZER_PROFILES = {
    "qwen35": ((QWEN35_PATTERN,), True, False),
    "qwen4": ((QWEN35_PATTERN,), False, True),
    "flint": (FLINT_PATTERNS, False, False),
    "inkling2": ((INKLING2_PATTERN,), False, True),
    "llama4": ((INKLING2_PATTERN,), False, False),
    "tekken-num3": ((TEKKEN_NUM3_PATTERN,), False, True),
    "joyai-llm": (DEEPSEEK_PATTERNS, False, False),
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


def tokenizer_files(metadata):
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
        metadata.require("tokenizer.ggml.model", str) != "gpt2"
        or (
            profile := TOKENIZER_PROFILES.get(
                metadata.require("tokenizer.ggml.pre", str)
            )
        )
        is None
        # Another family's would lose its own profile under llama4.
        or (
            metadata.values["tokenizer.ggml.pre"] == "llama4"
            and metadata.values.get("general.architecture") != "muse-glimmer"
        )
    ):
        raise ModelError(
            "unsupported GGUF tokenizer profile; expected gpt2/"
            + " or gpt2/".join(TOKENIZER_PROFILES)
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


def require_first_part(metadata):
    """Reject a part of a split GGUF but its first, which alone describes the
    model, as DeepSeek-V4.1's variants share their Engram tables as a last
    part."""
    part = metadata.values.get("split.no")
    if type(part) is int and part > 0:
        raise ModelError(
            f"this GGUF is part {part + 1} of a split GGUF, which only its first "
            "part describes; select a variant"
        )


def text_architecture(metadata):
    require_first_part(metadata)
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
        "num_key_value_heads": "attention.head_count_kv",
        "head_dim": "attention.key_length",
    }
    if architecture.moe:
        # A pruned release keeps fewer than its family.
        fields["num_experts"] = "expert_count"
    stated = (
        architecture.text_config(metadata, arch) if architecture.text_config else {}
    )
    text = {
        name: stated[name] if name in stated else layer_size(metadata, arch, key)
        for name, key in fields.items()
    }
    text.update(
        num_hidden_layers=loaded_layers(metadata, arch),
        model_type=architecture.model_type,
        vocab_size=len(metadata.require("tokenizer.ggml.tokens", list)),
    )
    text.update(stated)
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
    """The positive size at the header's `name`, stated once or per layer: the one value
    that `layers`, by default all the loaded ones, share."""
    key = f"{arch}.{name}"
    values = metadata.values.get(key)
    if type(values) is not list:
        return metadata.positive(key)
    count = loaded_layers(metadata, arch)
    shared = set()
    # An array may state the MTP layers' too.
    if len(values) in (count, metadata.values[arch + ".block_count"]):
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


# DeepSeek-V4.1's router, sqrt(softplus) of its logits.
SQRT_SOFTPLUS_GATING = 4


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


def deepseek41_text_config(metadata, arch):
    """What DeepSeek-V4.1's config.json states beyond the sizes every
    architecture's does, from its header, by that file's keys: the low-rank query and grouped output projections, the RoPE and its
    YaRN scaling, the router (its sqrt-softplus gating as scoring_func, its
    correction bias implied by the tensors), the sliding window, the
    compressed KV and its sources, the two-level indexer, the
    hyper-connections, the Engram tables (the ple.* keys) and the token that
    ends a turn. The header states the Engram hash's primes, not the
    vocabularies they were chosen from (engram_vocab_size and
    engram_compressed_vocab_size). The SwiGLU clamp must be one value for
    every routed and shared expert."""

    def number(key, kind=int):
        value = metadata.require(f"{arch}.{key}", kind)
        if kind is int and value < 0:
            raise ModelError(f"invalid GGUF metadata: {arch}.{key}")
        return value

    def numbers(key, kind=int):
        values = metadata.values.get(f"{arch}.{key}")
        if (
            type(values) is not list
            or not values
            or any(type(v) is not kind for v in values)
        ):
            raise ModelError(f"missing or invalid GGUF metadata: {arch}.{key}")
        return values

    if f"{arch}.engram.file" in metadata.values:
        raise ModelError(
            "this GGUF holds DeepSeek-V4.1 in the layout ISTA-DASLab published "
            "until October 27, 2026, its Engram tables in a file the backbone "
            "names; Splash reads llama.cpp's layout (b11870 and newer): install "
            "the repository's current revision, or convert local files with its "
            "convert_ds41_upstream.py"
        )
    if number("expert_gating_func") != SQRT_SOFTPLUS_GATING:
        raise ModelError(f"unsupported GGUF expert gating function in {arch}")
    if metadata.require(f"{arch}.rope.scaling.type", str) != "yarn":
        raise ModelError(f"unsupported GGUF RoPE scaling in {arch}")
    if number("attention.value_length") != number("attention.key_length"):
        raise ModelError(f"invalid GGUF metadata: {arch}.attention.value_length")
    clamps = set(numbers("swiglu_clamp_exp", float)) | set(
        numbers("swiglu_clamp_shexp", float)
    )
    if len(clamps) != 1:
        raise ModelError(f"unsupported GGUF SwiGLU clamps in {arch}")
    engram_layers = layer_ids(metadata, "ple.layers")
    return {
        "moe_intermediate_size": metadata.positive(
            arch + ".expert_feed_forward_length"
        ),
        "qk_rope_head_dim": metadata.positive(arch + ".rope.dimension_count"),
        "q_lora_rank": metadata.positive(arch + ".attention.q_lora_rank"),
        "o_lora_rank": metadata.positive(arch + ".attention.output_lora_rank"),
        "o_groups": metadata.positive(arch + ".attention.output_group_count"),
        "swiglu_limit": clamps.pop(),
        "rms_norm_eps": number("attention.layer_norm_rms_epsilon", float),
        "rope_theta": number("rope.freq_base", float),
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": number("rope.scaling.factor", float),
            "beta_fast": number("rope.scaling.yarn_beta_fast", float),
            "beta_slow": number("rope.scaling.yarn_beta_slow", float),
            "original_max_position_embeddings": metadata.positive(
                arch + ".rope.scaling.original_context_length"
            ),
        },
        "n_routed_experts": metadata.positive(arch + ".expert_count"),
        "n_shared_experts": metadata.positive(arch + ".expert_shared_count"),
        "num_experts_per_tok": metadata.positive(arch + ".expert_used_count"),
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": metadata.require(arch + ".expert_weights_norm", bool),
        "routed_scaling_factor": number("expert_weights_scale", float),
        "sliding_window": metadata.positive(arch + ".attention.sliding_window"),
        "compress_ratios": numbers("attention.compress_ratios"),
        "compress_rope_theta": number("attention.compress_rope_freq_base", float),
        "kv_source_layer_ids": layer_ids(metadata, "attention.kv_source_layers"),
        "index_source_layer_ids": layer_ids(
            metadata, "attention.indexer.source_layers"
        ),
        "index_n_heads": metadata.positive(arch + ".attention.indexer.head_count"),
        "index_head_dim": metadata.positive(arch + ".attention.indexer.key_length"),
        "index_topk": metadata.positive(arch + ".attention.indexer.top_k"),
        "candidate_source_layer_id": number("attention.indexer.candidate_source_layer"),
        "candidate_topk_blocks": metadata.positive(
            arch + ".attention.indexer.candidate_top_k_blocks"
        ),
        "candidate_block_size": metadata.positive(
            arch + ".attention.indexer.candidate_block_size"
        ),
        "hc_mult": metadata.positive(arch + ".hyper_connection.count"),
        "hc_sinkhorn_iters": metadata.positive(
            arch + ".hyper_connection.sinkhorn_iterations"
        ),
        "hc_eps": number("hyper_connection.epsilon", float),
        "engram_layer_ids": engram_layers,
        "engram_num_embeddings": engram_rows(metadata, arch, len(engram_layers)),
        "engram_max_ngram_size": metadata.positive(arch + ".ple.ngram_size"),
        "engram_n_heads": metadata.positive(arch + ".ple.heads_per_ngram"),
        "engram_head_dim": metadata.positive(
            arch + ".embedding_length_per_layer_input"
        ),
        "engram_pad_token_id": number("engram.pad_token_id"),
        "eos_token_id": metadata.require("tokenizer.ggml.eos_token_id", int),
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


def nemochonk_text_config(metadata, arch):
    """What Mistral 5 Nano's text_config states beyond the sizes every architecture's
    does. A layer is a mixer and its FFN, if it has one."""

    def key(name):
        return f"{arch}.{name}"

    def layers_with(name):
        """The loaded layers where the header's array `name` is not 0."""
        values = metadata.require(key(name), list)
        # An array may state the MTP layers' too (layer_size).
        if len(values) not in (layers, metadata.values[key("block_count")]):
            raise ModelError("invalid GGUF metadata: " + key(name))
        return [layer for layer, size in enumerate(values[:layers]) if size]

    gating = metadata.require(key("expert_gating_func"), int)
    if gating not in EXPERT_GATING_FUNCTIONS:
        raise ModelError(f"unsupported GGUF expert gating function: {gating}")
    layers = loaded_layers(metadata, arch)
    attention, dense, mixture = (
        "attention.head_count_kv",
        "feed_forward_length",
        "expert_feed_forward_length",
    )
    marks = {"*": attention, "-": dense, "E": mixture}
    marked = {mark: layers_with(name) for mark, name in marks.items()}
    if set(marked["-"]) & set(marked["E"]):
        raise ModelError("invalid GGUF metadata: " + key(dense))
    pattern = "".join(
        ("*" if layer in marked["*"] else "M")
        + "".join(mark for mark in "-E" if layer in marked[mark])
        for layer in range(layers)
    )
    heads = metadata.positive(key("ssm.group_count"))
    return {
        "num_key_value_heads": layer_size(metadata, arch, attention, marked["*"]),
        "v_head_dim": metadata.positive(key("attention.value_length")),
        "intermediate_size": layer_size(metadata, arch, dense, marked["-"]),
        "rms_norm_eps": real(metadata, key("attention.layer_norm_rms_epsilon")),
        "hybrid_layer_pattern": pattern,
        "num_residual_streams": metadata.positive(key("hyper_connection.count")),
        "linear_num_key_heads": heads,
        "linear_key_head_dim": metadata.positive(key("ssm.state_size")),
        "linear_value_head_dim": metadata.positive(key("ssm.inner_size")) // heads,
        "linear_conv_kernel_dim": metadata.positive(key("ssm.conv_kernel")),
        "n_routed_experts": metadata.positive(key("expert_count")),
        "num_experts_per_tok": metadata.positive(key("expert_used_count")),
        "moe_intermediate_size": layer_size(metadata, arch, mixture, marked["E"]),
        "moe_latent_size": metadata.positive(key("moe_latent_size")),
        "n_shared_experts": metadata.positive(key("expert_shared_count")),
        "routed_scaling_factor": real(metadata, key("expert_weights_scale")),
        "router_bias_space": metadata.require(key("router_bias_space"), str),
        "scoring_func": EXPERT_GATING_FUNCTIONS[gating],
        "norm_topk_prob": metadata.require(key("expert_weights_norm"), bool),
        "index_topk": metadata.positive(key("attention.indexer.top_k")),
        "index_n_heads": metadata.positive(key("attention.indexer.head_count")),
        "index_head_dim": metadata.positive(key("attention.indexer.key_length")),
        "indexer_norm_eps": real(metadata, key("attention.layer_norm_epsilon")),
        "eos_token_id": metadata.require("tokenizer.ggml.eos_token_id", int),
    }


# The projector types of the towers Splash loads (ModelFamily.projector_type). An
# earlier muse-glimmer does not load: its header cannot tell 1.0's tower from 1.5's, and
# its patch embedding, two frames' summed, holds values BF16 does not.
QWEN_PROJECTOR = "qwen3vl_merger"
INKLING_PROJECTOR = "inkling2v"
MUSE_GLIMMER_PROJECTOR = "muse-glimmer-1.5"
# With a patch merger, as every release since Mistral Small 3.1 has.
PIXTRAL_PROJECTOR = "pixtral"


def engram_rows(metadata, arch, layers):
    """The rows of each of DeepSeek-V4.1's `layers` Engram layers in their
    one table (per_layer_token_embd): the sum of its heads' vocabularies,
    (ple.ngram_size - 1) * ple.heads_per_ngram of ple.head_vocab_sizes per
    layer, which lie back to back in the table from its first row, each from
    its entry of ple.head_offsets."""
    heads = (metadata.positive(arch + ".ple.ngram_size") - 1) * metadata.positive(
        arch + ".ple.heads_per_ngram"
    )
    sizes = metadata.values.get(arch + ".ple.head_vocab_sizes")
    offsets = metadata.values.get(arch + ".ple.head_offsets")
    if (
        type(sizes) is not list
        or len(sizes) != layers * heads
        or any(type(size) is not int or size <= 0 for size in sizes)
    ):
        raise ModelError(
            f"missing or invalid GGUF metadata: {arch}.ple.head_vocab_sizes"
        )
    if offsets != [sum(sizes[:head]) for head in range(len(sizes))]:
        raise ModelError(f"missing or invalid GGUF metadata: {arch}.ple.head_offsets")
    return [sum(sizes[layer * heads : (layer + 1) * heads]) for layer in range(layers)]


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
    if layers > len(vision.tensors):
        raise ModelError("invalid GGUF metadata: clip.vision.block_count")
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


def pixtral_vision_config(vision):
    """A Pixtral tower's vision_config as Mistral 5's config.json states it."""
    fields = {
        "num_hidden_layers": "block_count",
        "hidden_size": "embedding_length",
        "num_attention_heads": "attention.head_count",
        "intermediate_size": "feed_forward_length",
        "patch_size": "patch_size",
        "image_size": "image_size",
    }
    if vision.require("clip.use_silu", bool) is not True:
        raise ModelError("unsupported GGUF vision architecture")
    return {
        name: vision.positive("clip.vision." + key) for name, key in fields.items()
    } | {
        "model_type": "pixtral",
        "hidden_act": "silu",
        "rope_theta": 10000.0,
        "rms_norm_eps": real(vision, "clip.vision.attention.layer_norm_epsilon"),
    }


def projector_config(vision):
    """The keys a config.json states of its projector beside its vision_config: Mistral
    5's and Muse Glimmer 1.5's; none for another's."""
    kind = projector_type(vision)
    if kind == PIXTRAL_PROJECTOR:
        return {
            "spatial_merge_size": vision.positive("clip.vision.spatial_merge_size"),
            "projector_gelu_tanh_approximate": True,
            "add_pre_mm_projector_layer_norm": "mm.input_norm.weight" in vision.tensors,
            "adapter_bias": "mm.1.bias" in vision.tensors,
        }
    if kind != MUSE_GLIMMER_PROJECTOR:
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
    if kind == MUSE_GLIMMER_PROJECTOR:
        return muse_glimmer_vision_config(vision)
    if kind == PIXTRAL_PROJECTOR:
        return pixtral_vision_config(vision)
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
    normalization = {
        "image_mean": vision.require("clip.vision.image_mean", list),
        "image_std": vision.require("clip.vision.image_std", list),
    }
    if config.get("model_type") == "pixtral":
        # As transformers' PixtralImageProcessor states it.
        side = config["patch_size"]
        return {
            "patch_size": {"height": side, "width": side},
            "size": {"longest_edge": config["image_size"]},
            **normalization,
        }
    if config.get("model_type") == "inkling2_vision":
        patch, temporal = config["native_patch_size"], {}
        merge = config["adapter_merge_size"]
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
        **normalization,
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


def layer_ids(metadata, key):
    """The header's array `key` of layer indices, ascending, each a loaded
    layer's."""
    arch = text_architecture(metadata)
    values = metadata.values.get(f"{arch}.{key}")
    layers = loaded_layers(metadata, arch)
    if (
        type(values) is not list
        or any(type(value) is not int or not 0 <= value < layers for value in values)
        or values != sorted(set(values))
    ):
        raise ModelError(f"missing or invalid GGUF metadata: {arch}.{key}")
    return values


def last_part(first, header):
    """Whether header is the last part of the split GGUF whose first part's
    header is first, by their split.* keys alone: as DeepSeek-V4.1's variants
    share their Engram tables, a repository may keep that part once, under a
    name of its own."""
    count = first.values.get("split.count")
    return (
        type(count) is int
        and count > 1
        and "general.architecture" not in header.values
        and header.values.get("split.no") == count - 1
        and header.values.get("split.count") == count
        and header.values.get("split.tensors.count")
        == first.values.get("split.tensors.count")
    )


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
    "deepseek41": Architecture(
        "deepseek_v41_text",
        moe=True,
        text_config=deepseek41_text_config,
    ),
    "inkling2_loop": Architecture(
        "inkling2_loop_text", moe=True, text_config=inkling2_text_config
    ),
    "inkling2": Architecture(
        "inkling2_loop_text", moe=True, text_config=inkling2_text_config
    ),
    "muse-glimmer": Architecture(
        "muse_glimmer_text", moe=False, text_config=muse_glimmer_text_config
    ),
    "nemochonk": Architecture(
        "mistral_large5", moe=True, text_config=nemochonk_text_config
    ),
}
