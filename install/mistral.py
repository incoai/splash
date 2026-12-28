"""Read a release in Mistral's own format: params.json and tekken.json beside its
consolidated safetensors shards, in place of a config.json and a tokenizer.json.

Both derive the files Splash serves by, as gguf.py's header does. The shards load as
they are (NemoChonkSafetensors.cpp, PixtralVision.cpp).
"""

from __future__ import annotations

import base64
import binascii

from . import gguf, models
from .models import ModelError

PARAMS = "params.json"
TEKKEN = "tekken.json"
# What the shards' names begin with, in place of MLX's model.
WEIGHTS = "consolidated"

# The version of what derived_files makes, as gguf.ADAPTER is.
ADAPTER = "1"
# The files derived_files derives, by assembly path. A family serves its own chat
# template, as tekken.json holds none.
DERIVED_FILES = (
    "config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
)

# What params.json states that no config.json does and the engine computes one way.
FIXED = {
    "nope": "nope",
    "ffn_type": "squared_relu",
    "layer_naming_convention": "megatron",
    "ragged_attention": None,
    "softmax_tanh_gating": None,
    "llama_4_scaling": None,
    "q_lora_rank": None,
    "kv_lora_rank": None,
    "qk_rope_head_dim": None,
    "qk_nope_head_dim": None,
    "yarn": None,
    "kv_sharing": None,
    "ssmax_scaling": False,
    "lerope": False,
    "dsa.rope_head_dim": 0,
    "dsa.match_nope": True,
    "dsa.ssmax_scaling": False,
    "moe.num_expert_groups": 1,
    "moe.num_expert_groups_per_tok": 1,
    "moe.expert_latent_rms_norm": True,
    "moe.shortcut_moe_pos1": True,
    "moe.renorm_strategy": "NORMALIZED_SIGMOID",
    "moe.use_load_balancing_bias": True,
    "gdp.output_gate": "mamba2",
    "gdp.decay.activation": "softplus",
    "residual.residual_discount": None,
    "residual.wide_residual.wide_embedding": False,
}
FIXED_VISION = {"mm_projector_id": "patch_merge", "num_channels": 3}

# A config.json's key -> the params.json key that states its value.
TEXT_KEYS = {
    "hidden_size": "dim",
    "vocab_size": "vocab_size",
    "max_position_embeddings": "max_position_embeddings",
    "num_attention_heads": "n_heads",
    "num_key_value_heads": "n_kv_heads",
    "head_dim": "head_dim",
    "intermediate_size": "hidden_dim",
    "rms_norm_eps": "norm_eps",
    "tie_word_embeddings": "tied_embeddings",
    "hybrid_layer_pattern": "hybrid_layer_pattern",
    "activation_tanh_clamp_scale": "squared_relu_tanh_clamp_scale",
    "num_residual_streams": "residual.wide_residual.num_residuals",
    "wide_residual_max_forget": "residual.wide_residual.retention.max_forget",
    "linear_num_key_heads": "gdp.n_qk_heads",
    "linear_num_value_heads": "gdp.n_v_heads",
    "linear_key_head_dim": "gdp.qk_head_dim",
    "linear_value_head_dim": "gdp.v_head_dim",
    "linear_conv_kernel_dim": "gdp.conv_kernel_size",
    "linear_num_householder": "gdp.num_householder",
    "num_experts": "moe.num_experts",
    "n_routed_experts": "moe.num_experts",
    "num_experts_per_tok": "moe.num_experts_per_tok",
    "moe_intermediate_size": "moe.expert_hidden_dim",
    "moe_latent_size": "moe.expert_latent_dim",
    "n_shared_experts": "moe.num_shared_experts",
    "routed_scaling_factor": "moe.routed_scale",
    "router_bias_space": "moe.router_bias_space",
    "index_topk": "dsa.topk",
    "index_n_heads": "dsa.n_heads",
    "index_head_dim": "dsa.head_dim",
    "indexer_norm_eps": "dsa.norm_eps",
}
# What a vision_config, then the keys beside it, take from vision_encoder by one name.
VISION_KEYS = (
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "intermediate_size",
    "patch_size",
    "image_size",
    "rope_theta",
)
PROJECTOR_KEYS = (
    "spatial_merge_size",
    "projector_gelu_tanh_approximate",
    "add_pre_mm_projector_layer_norm",
    "adapter_bias",
)


def released(files):
    """Whether files hold a model in Mistral's own format alone."""
    return {PARAMS, TEKKEN} <= set(files) and "config.json" not in files


def derived_files(params, tekken):
    """DERIVED_FILES' contents, from the paths of a params.json and a tekken.json."""
    config = model_config(models.read_json(params))
    length = config["text_config"]["max_position_embeddings"]
    return {
        "config.json": models.json_bytes(config),
        **tokenizer_files(models.read_json(tekken), length),
    }


def _stated(params, key):
    """The value at a dotted key; None where params state none."""
    for name in key.split("."):
        params = params.get(name) if isinstance(params, dict) else None
    return params


def _taken(params, keys):
    """Name -> the value at the key keys give it, which params must state."""
    values = {name: _stated(params, key) for name, key in keys.items()}
    if missing := sorted({keys[n] for n, value in values.items() if value is None}):
        raise ModelError(f"{PARAMS} does not state {', '.join(missing)}")
    return values


def _require_fixed(params, fixed):
    for key, value in fixed.items():
        stated = _stated(params, key)
        if type(stated) is not type(value) or stated != value:
            raise ModelError(f"{PARAMS} states an unsupported {key}: {stated!r}")


def model_config(params):
    """Mistral 5 Nano's config.json, as params.json states it. The engine checks every
    size."""
    if not isinstance(_stated(params, "hybrid_layer_pattern"), str):
        raise ModelError(
            f"{PARAMS} describes no model Splash loads in Mistral's own format; it "
            "loads Mistral 5 Nano's"
        )
    _require_fixed(params, FIXED)
    text = _taken(params, TEXT_KEYS)
    # Every mixer, FFN and mixture is a layer here; config.json counts the mixers.
    pattern = text["hybrid_layer_pattern"]
    if _stated(params, "n_layers") != len(pattern):
        raise ModelError(f"{PARAMS} states an unsupported n_layers")
    # Each attending layer has an indexer of its own.
    indexers = ",".join("full" if mark == "*" else "off" for mark in pattern)
    if _stated(params, "dsa.sharing") != indexers:
        raise ModelError(f"{PARAMS} states an unsupported dsa.sharing")
    text |= {
        "model_type": "mistral_large5",
        "num_hidden_layers": sum(mark in "M*" for mark in pattern),
        # Null: as wide as a query's head.
        "v_head_dim": _stated(params, "v_head_dim") or text["head_dim"],
        "linear_decay_lower_bound": _stated(params, "gdp.decay.lower_bound"),
        # The two that NORMALIZED_SIGMOID names.
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
    }
    config = {"model_type": "mistral_large5", "text_config": text}
    vision = params.get("vision_encoder")
    if vision is None:
        return config
    _require_fixed(vision, FIXED_VISION)
    return config | {
        "vision_config": _taken(vision, {name: name for name in VISION_KEYS})
        | {
            "model_type": "pixtral",
            "hidden_act": "silu",
            "rms_norm_eps": 1e-05,
        },
        **_taken(vision, {name: name for name in PROJECTOR_KEYS}),
    }


def processor_config(params, mean, deviation):
    """How the tower takes images, as gguf.processor_config states it. The normalization
    is Pixtral's, which params.json leaves to the model's code."""
    vision = params.get("vision_encoder")
    side = _stated(vision, "patch_size")
    return {
        "patch_size": {"height": side, "width": side},
        "size": {"longest_edge": _stated(vision, "max_image_size")},
        "image_mean": mean,
        "image_std": deviation,
    }


def _byte_characters():
    """Byte -> the character that byte-level BPE writes it as."""
    printable = [*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100)]
    others = [byte for byte in range(0x100) if byte not in printable]
    return {byte: byte for byte in printable} | {
        byte: 0x100 + index for index, byte in enumerate(others)
    }


def _ranked(entries, count, kind):
    """The first count entries of a tekken list, which come in the order of their
    rank."""
    entries = entries[:count] if isinstance(entries, list) else []
    if len(entries) != count or any(
        not isinstance(entry, dict) or entry.get("rank") != rank
        for rank, entry in enumerate(entries)
    ):
        raise ModelError(f"invalid {TEKKEN} {kind}")
    return entries


def _merges(ranks):
    """The merges of a vocabulary given as each token's rank: a token's, in the order of
    the ranks of its halves, before any later token's."""
    for token in ranks:
        halves = [(token[:cut], token[cut:]) for cut in range(1, len(token))]
        yield from sorted(
            (pair for pair in halves if pair[0] in ranks and pair[1] in ranks),
            key=lambda pair: (ranks[pair[0]], ranks[pair[1]]),
        )


def tokenizer_files(tekken, length):
    """tokenizer.json and tokenizer_config.json, by assembly path, of a tekken.json's
    tokenizer for a context of length tokens."""
    config = tekken.get("config")
    size, reserved = (
        _stated(config, key)
        for key in ("default_vocab_size", "default_num_special_tokens")
    )
    if type(size) is not int or type(reserved) is not int or not 0 < reserved < size:
        raise ModelError(f"invalid {TEKKEN} vocabulary size")
    profile = gguf.TOKENIZER_PROFILES["tekken-num3"]
    if (_stated(config, "pattern"),) != profile[0]:
        raise ModelError(f"unsupported {TEKKEN} pattern")
    # The special tokens' IDs come before the vocabulary's.
    special = _ranked(tekken.get("special_tokens"), reserved, "special tokens")
    vocabulary = _ranked(tekken.get("vocab"), size - reserved, "vocabulary")
    names = [entry.get("token_str") for entry in special]
    controls = [entry.get("is_control") for entry in special]
    if not all(isinstance(name, str) and name for name in names) or not all(
        type(control) is bool for control in controls
    ):
        raise ModelError(f"invalid {TEKKEN} special tokens")
    characters = _byte_characters()
    try:
        texts = [
            base64.b64decode(entry["token_bytes"], validate=True)
            .decode("latin-1")
            .translate(characters)
            for entry in vocabulary
        ]
    except (KeyError, TypeError, ValueError, binascii.Error) as error:
        raise ModelError(f"invalid {TEKKEN} vocabulary") from error
    tokens = names + texts
    if "" in texts or len(set(tokens)) != len(tokens):
        raise ModelError(f"invalid {TEKKEN} vocabulary")
    named = {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>"}
    if missing := sorted(set(named.values()) - set(names)):
        raise ModelError(f"{TEKKEN} lacks the special tokens {', '.join(missing)}")
    return gguf.byte_level_tokenizer(
        tokens,
        list(_merges({text: rank for rank, text in enumerate(texts)})),
        profile,
        added=dict(enumerate(controls)),
        named=named,
        length=length,
        bos=names.index(named["bos_token"]),
    )
