"""Hy4-flash DFly2 / DFly2.1 drafter: the checkpoint's last shard -> a BF16 GGUF.

tencent/Hy4-flash ships DFly2 (87 tensors, model-00148-of-00148.safetensors), tencent/Hy4.1-flash
DFly2.1 (91 tensors, model-00132-of-00132.safetensors); each alone in its checkpoint's last shard
(model.dfly_layers.*). This writes them under the names the Hy4 GGUF gives a trunk layer, so the
engine plans their images with the trunk's builders (model/Hy4Gguf.cpp, planHy4DflyImages):

- layer i (blk.i.): attn_norm (input_layernorm), attn_q_a, attn_q_a_norm, attn_q_b,
  attn_kv_a_mqa, attn_kv_a_norm, attn_k_b / attn_v_b (kv_b_proj split per head as the target's
  GGUF stores them: k_b [heads][kv_rank][qk_nope], v_b [heads][v_head][kv_rank]), attn_gate
  (linear_gate), attn_output (o_proj), attn_sinks (learnable_sink_param),
  post_attention_norm (post_proj_norm, after o_proj), ffn_norm (post_attention_layernorm,
  before the MLP), ffn_gate / ffn_up / ffn_down (dense SwiGLU).
- dfly.fusion_{enorm,hnorm,eh_proj,gate}, dfly.correction_{hidden_norm,embed_norm,gate,up,down},
  dfly.final_norm, dfly.confidence{,_bias}.

DFly2 corrects each slot's hidden row (hidden_correction: down maps back to the hidden width).
DFly2.1 corrects its logits instead (logit_correction: down maps to a rank, and
dfly.correction_out maps that to the vocabulary, scaled by dfly.correction_scale per draft), adds
the fused anchor to the block's first three slots (mtp_fusion gate, gate1, gate2: dfly.fusion_gate
holds one row per slot), predicts its first draft from the anchor's own slot, and its confidence
head reads the hidden row beside the scaled correction rank.

Matrices stay BF16 as released; norms, sinks, gates, scales and the confidence head are written
F32 (their BF16 values widened exactly). Metadata records the drafter's configuration
(config.json's dfly_*): block_size, sample_from_anchor, fusion_slots, logit_correction_rank (0
for the hidden correction) and confidence_with_correction.

Usage (gguf-py from LLAMA_CPP, a llama.cpp checkout, when gguf is not installed):

    python -I dev/tools/hy4_dfly_gguf.py model-00148-of-00148.safetensors dfly.gguf \\
        --gguf-py LLAMA_CPP/gguf-py [--config config.json]

--config checks the shard against the checkpoint's config.json dfly_* keys and takes its block size.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

ARCHITECTURE = "hy4-dfly"
HEADS, NOPE, VALUE, KV_RANK = 32, 192, 256, 512
TARGET_LAYERS = [25, 29, 33, 37, 41]
# The block its training used (AngelSpec's dflash_block_size: 8); Tencent
# serves five drafts of it (config.json's num_speculative_tokens).
MASK_TOKEN, BLOCK = 120009, 8


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise SystemExit(f"{name}: expected BF16, found {info['dtype']}")
        begin, end = info["data_offsets"]
        tensors[name] = data[begin:end].view(np.uint16).reshape(info["shape"])
    return tensors


def widen(bf16: np.ndarray) -> np.ndarray:
    return (bf16.astype(np.uint32) << 16).view(np.float32)


def dfly_settings(src: dict[str, np.ndarray], config: dict | None) -> dict:
    """The drafter's variant from its tensors, checked against config.json where given."""
    d = "model.dfly_layers."
    logit = d + "logit_correction.out_proj.weight" in src
    settings = {
        "block_size": BLOCK,
        "sample_from_anchor": logit,
        "fusion_slots": 3 if d + "mtp_fusion.gate1" in src else 1,
        "logit_correction_rank": int(
            src[d + "logit_correction.down_proj.weight"].shape[0]
        )
        if logit
        else 0,
    }
    width = src[d + "confidence_head.proj.weight"].shape[-1]
    hidden = src[d + "final_norm.weight"].shape[0]
    settings["confidence_with_correction"] = bool(
        width == hidden + settings["logit_correction_rank"] and logit
    )
    if not config:
        return settings
    text = config.get("text_config", {})

    def key(name, default=None):
        return config.get(f"dfly_{name}", text.get(f"dfly_{name}", default))

    expected = {
        "sample_from_anchor": bool(key("sample_from_anchor", False)),
        "fusion_slots": 3 if key("mtp_fusion", "slot0") == "fuse012" else 1,
        "logit_correction_rank": int(key("logit_correction_rank") or 0)
        if key("enable_logit_correction", False)
        else 0,
        "confidence_with_correction": bool(key("confidence_head_with_lc", False)),
    }
    for name, value in expected.items():
        if settings[name] != value:
            raise SystemExit(
                f"config.json gives {name} {value}, the shard's tensors {settings[name]}"
            )
    if key("enable_logit_correction", False):
        slots = key("logit_correction_num_slots")
        if slots != src[d + "logit_correction.slot_scale"].shape[0]:
            raise SystemExit(
                "config.json's logit_correction_num_slots is not the shard's"
            )
    if key("has_own_lm_head", False) or key("enable_ihc", False):
        raise SystemExit("a drafter with its own LM head or iHC is not this format's")
    if key("attn_causal", True) is not True or key("mlp_type", "dense") != "dense":
        raise SystemExit("the drafter's attention must be causal and its FFN dense")
    if key("mask_token_id", MASK_TOKEN) != MASK_TOKEN:
        raise SystemExit("the drafter's mask token is not the one this format records")
    if key("target_kv_layers", TARGET_LAYERS) != TARGET_LAYERS:
        raise SystemExit(
            "the drafter's target layers are not the ones this format records"
        )
    settings["block_size"] = int(key("block_size", BLOCK))
    return settings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shard", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gguf-py", type=Path)
    ap.add_argument("--config", type=Path, help="the checkpoint's config.json")
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, str(args.gguf_py.expanduser()))
    import gguf  # noqa: PLC0415

    src = read_safetensors(args.shard)
    config = json.loads(args.config.read_text()) if args.config else None
    settings = dfly_settings(src, config)
    used: set[str] = set()

    def take(name: str) -> np.ndarray:
        used.add(name)
        return src[name]

    writer = gguf.GGUFWriter(str(args.out), ARCHITECTURE)
    writer.add_uint32(f"{ARCHITECTURE}.block_count", len(TARGET_LAYERS))
    writer.add_array(f"{ARCHITECTURE}.target_kv_layers", TARGET_LAYERS)
    writer.add_uint32(f"{ARCHITECTURE}.target_index_topk", 2048)
    writer.add_uint32(f"{ARCHITECTURE}.mask_token_id", MASK_TOKEN)
    writer.add_uint32(f"{ARCHITECTURE}.block_size", settings["block_size"])
    writer.add_uint32(f"{ARCHITECTURE}.attention.head_count", HEADS)
    writer.add_bool(
        f"{ARCHITECTURE}.sample_from_anchor", settings["sample_from_anchor"]
    )
    writer.add_uint32(f"{ARCHITECTURE}.fusion_slots", settings["fusion_slots"])
    writer.add_uint32(
        f"{ARCHITECTURE}.logit_correction_rank", settings["logit_correction_rank"]
    )
    writer.add_bool(
        f"{ARCHITECTURE}.confidence_with_correction",
        settings["confidence_with_correction"],
    )

    def matrix(name: str, values: np.ndarray) -> None:
        writer.add_tensor(
            name,
            np.ascontiguousarray(values),
            raw_shape=values.shape,
            raw_dtype=gguf.GGMLQuantizationType.BF16,
        )

    def vector(name: str, values: np.ndarray) -> None:
        writer.add_tensor(name, np.ascontiguousarray(widen(values)))

    for i in range(len(TARGET_LAYERS)):
        s, p = f"model.dfly_layers.{i}.", f"blk.{i}."
        vector(p + "attn_norm.weight", take(s + "input_layernorm.weight"))
        matrix(p + "attn_q_a.weight", take(s + "self_attn.q_a_proj.weight"))
        vector(p + "attn_q_a_norm.weight", take(s + "self_attn.q_a_layernorm.weight"))
        matrix(p + "attn_q_b.weight", take(s + "self_attn.q_b_proj.weight"))
        matrix(
            p + "attn_kv_a_mqa.weight", take(s + "self_attn.kv_a_proj_with_mqa.weight")
        )
        vector(p + "attn_kv_a_norm.weight", take(s + "self_attn.kv_a_layernorm.weight"))
        kv_b = take(s + "self_attn.kv_b_proj.weight").reshape(
            HEADS, NOPE + VALUE, KV_RANK
        )
        matrix(p + "attn_k_b.weight", kv_b[:, :NOPE, :].transpose(0, 2, 1))
        matrix(p + "attn_v_b.weight", kv_b[:, NOPE:, :])
        matrix(p + "attn_gate.weight", take(s + "self_attn.linear_gate.weight"))
        matrix(p + "attn_output.weight", take(s + "self_attn.o_proj.weight"))
        vector(p + "attn_sinks.weight", take(s + "self_attn.learnable_sink_param"))
        vector(
            p + "post_attention_norm.weight",
            take(s + "self_attn.post_proj_norm.weight"),
        )
        vector(p + "ffn_norm.weight", take(s + "post_attention_layernorm.weight"))
        matrix(p + "ffn_gate.weight", take(s + "mlp.gate_proj.weight"))
        matrix(p + "ffn_up.weight", take(s + "mlp.up_proj.weight"))
        matrix(p + "ffn_down.weight", take(s + "mlp.down_proj.weight"))

    d = "model.dfly_layers."
    vector("dfly.fusion_enorm.weight", take(d + "mtp_fusion.enorm.weight"))
    vector("dfly.fusion_hnorm.weight", take(d + "mtp_fusion.hnorm.weight"))
    matrix("dfly.fusion_eh_proj.weight", take(d + "mtp_fusion.eh_proj.weight"))
    gates = ["mtp_fusion.gate", "mtp_fusion.gate1", "mtp_fusion.gate2"]
    vector(
        "dfly.fusion_gate.weight",
        np.stack([take(d + g) for g in gates[: settings["fusion_slots"]]])
        if settings["fusion_slots"] > 1
        else take(d + gates[0]),
    )
    c = d + (
        "logit_correction."
        if settings["logit_correction_rank"]
        else "hidden_correction."
    )
    vector("dfly.correction_hidden_norm.weight", take(c + "hidden_norm.weight"))
    vector("dfly.correction_embed_norm.weight", take(c + "embed_norm.weight"))
    matrix("dfly.correction_gate.weight", take(c + "gate_proj.weight"))
    matrix("dfly.correction_up.weight", take(c + "up_proj.weight"))
    matrix("dfly.correction_down.weight", take(c + "down_proj.weight"))
    if settings["logit_correction_rank"]:
        matrix("dfly.correction_out.weight", take(c + "out_proj.weight"))
        vector("dfly.correction_scale.weight", take(c + "slot_scale"))
    vector("dfly.final_norm.weight", take(d + "final_norm.weight"))
    vector(
        "dfly.confidence.weight", take(d + "confidence_head.proj.weight").reshape(-1)
    )
    vector("dfly.confidence_bias.weight", take(d + "confidence_head.proj.bias"))

    unused = sorted(set(src) - used)
    if unused:
        raise SystemExit(f"tensors left unconverted: {unused}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.out}: {len(used)} source tensors, {settings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
