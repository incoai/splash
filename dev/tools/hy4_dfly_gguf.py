"""Hy4-flash DFly2 drafter: tencent/Hy4-flash's model-00148-of-00148.safetensors -> a BF16 GGUF.

The drafter's 87 tensors (model.dfly_layers.*) ship alone in the checkpoint's last shard. This
writes them under the names the Hy4 GGUF gives a trunk layer, so the engine plans their images
with the trunk's builders (model/GgufImage.cpp, planHy4DflyImages):

- layer i (blk.i.): attn_norm (input_layernorm), attn_q_a, attn_q_a_norm, attn_q_b,
  attn_kv_a_mqa, attn_kv_a_norm, attn_k_b / attn_v_b (kv_b_proj split per head as the target's
  GGUF stores them: k_b [heads][kv_rank][qk_nope], v_b [heads][v_head][kv_rank]), attn_gate
  (linear_gate), attn_output (o_proj), attn_sinks (learnable_sink_param),
  post_attention_norm (post_proj_norm, after o_proj), ffn_norm (post_attention_layernorm,
  before the MLP), ffn_gate / ffn_up / ffn_down (dense SwiGLU).
- dfly.fusion_{enorm,hnorm,eh_proj,gate}, dfly.correction_{hidden_norm,embed_norm,gate,up,down},
  dfly.final_norm, dfly.confidence{,_bias}.

Matrices stay BF16 as released; norms, sinks and the fusion gate are written F32 (their BF16
values widened exactly). Metadata records the drafter's configuration (config.json's dfly_*).

Usage (gguf-py from LLAMA_CPP, a llama.cpp checkout, when gguf is not installed):

    python -I dev/tools/hy4_dfly_gguf.py model-00148-of-00148.safetensors dfly.gguf \\
        --gguf-py LLAMA_CPP/gguf-py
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shard", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--gguf-py", type=Path)
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, str(args.gguf_py.expanduser()))
    import gguf  # noqa: PLC0415

    src = read_safetensors(args.shard)
    used: set[str] = set()

    def take(name: str) -> np.ndarray:
        used.add(name)
        return src[name]

    writer = gguf.GGUFWriter(str(args.out), ARCHITECTURE)
    writer.add_uint32(f"{ARCHITECTURE}.block_count", len(TARGET_LAYERS))
    writer.add_array(f"{ARCHITECTURE}.target_kv_layers", TARGET_LAYERS)
    writer.add_uint32(f"{ARCHITECTURE}.target_index_topk", 2048)
    writer.add_uint32(f"{ARCHITECTURE}.mask_token_id", MASK_TOKEN)
    writer.add_uint32(f"{ARCHITECTURE}.block_size", BLOCK)
    writer.add_uint32(f"{ARCHITECTURE}.attention.head_count", HEADS)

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
    vector("dfly.fusion_gate.weight", take(d + "mtp_fusion.gate"))
    vector(
        "dfly.correction_hidden_norm.weight",
        take(d + "hidden_correction.hidden_norm.weight"),
    )
    vector(
        "dfly.correction_embed_norm.weight",
        take(d + "hidden_correction.embed_norm.weight"),
    )
    matrix(
        "dfly.correction_gate.weight", take(d + "hidden_correction.gate_proj.weight")
    )
    matrix("dfly.correction_up.weight", take(d + "hidden_correction.up_proj.weight"))
    matrix(
        "dfly.correction_down.weight", take(d + "hidden_correction.down_proj.weight")
    )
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
    print(f"{args.out}: {len(used)} source tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
