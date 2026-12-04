"""Hy4-flash vision tower: tencent/Hy4-flash's vit.* tensors -> an mmproj GGUF.

tencent/Hy4-flash ships its vision encoder (a SigLIP-shaped ViT: 27 pre-norm
LayerNorm blocks of width 1152, 16 heads, a tanh-GELU MLP of 4304, a learned
128 x 128 position grid) and its rmsnorm_mlp_adapter projector (RMSNorm, a 2x2
stride-2 conv to 4608, GELU, a 1x1 conv to the text width 3072, one learned
newline embedding per output row) beside the text model, under vit.*.
AngelSlim publishes a projector beside its GGUFs (mmproj-Hy4-flash-bf16.gguf
in AngelSlim/Hy4-flash-GGUF); for a GGUF repository without one, this writes
one from those tensors in the layout llama.cpp's converter gives it
(HYV4FlashVisionModel, projector type hy_v4_flash), so a projector converted
either way loads in Splash and in llama.cpp's mtmd:

- metadata: general.architecture clip, general.type mmproj, the clip.vision.*
  sizes of config.json's vision_config, image_size its max_image_size (2048:
  the position grid is image_size / patch_size), the encoder LayerNorm epsilon
  (rms_norm_eps, 1e-5), spatial_merge_size, use_gelu, and the processor's
  image_mean, image_std, min_pixels and max_pixels (processor_config.json's
  image_processor, or preprocessor_config.json).
- tensors, gguf-py's names: v.patch_embd, v.position_embd (row 0, an unused
  CLS slot, dropped: 16384 x 1152), v.blk.N.{ln1,attn_q,attn_k,attn_v,
  attn_out,ln2,ffn_up,ffn_down}, mm.pre_norm, mm.0 (proj.0, the 2x2 conv),
  mm.2 (proj.2, the 1x1 conv) and v.image_newline.
- types, as llama.cpp's converter chooses them: vectors, norms and the position
  table F32; the patch embedding and both convs F32, or F16 with --outtype f16;
  every other matrix the output type. BF16 values widen to F32 exactly; F16
  rounds them (llama.cpp's default output).

The input is a safetensors file (or a directory of them) holding the vit.*
tensors, with config.json and processor_config.json beside it: tencent's
checkpoint, or the vit.* tensors fetched out of it. Usage (gguf-py from
LLAMA_CPP, a llama.cpp checkout, when gguf is not installed):

    python -I dev/tools/hy4_mmproj_gguf.py HY4_DIR mmproj-Hy4-flash-BF16.gguf \\
        --gguf-py LLAMA_CPP/gguf-py
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

PROJECTOR = "hy_v4_flash"
# The tower the engine's kernels run (runtime/ops/Vision.hpp, Hy4 tower).
TOWER = {
    "num_hidden_layers": 27,
    "hidden_size": 1152,
    "intermediate_size": 4304,
    "num_attention_heads": 16,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "num_channels": 3,
    "out_hidden_size": 3072,
}


def read_safetensors(paths: list[Path]) -> dict[str, np.ndarray]:
    tensors = {}
    for path in paths:
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
        for name, info in header.items():
            if name == "__metadata__" or not name.startswith("vit."):
                continue
            if info["dtype"] != "BF16":
                raise SystemExit(f"{name}: expected BF16, found {info['dtype']}")
            begin, end = info["data_offsets"]
            tensors[name] = data[begin:end].view(np.uint16).reshape(info["shape"])
    return tensors


def widen(bf16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(bf16).astype(np.uint32) << 16).view(np.float32)


def processor(directory: Path) -> dict:
    """The image processor configuration, as llama.cpp's converter merges it:
    preprocessor_config.json, then processor_config.json's image_processor."""
    config = {}
    if (path := directory / "preprocessor_config.json").is_file():
        config |= json.loads(path.read_text())
    if (path := directory / "processor_config.json").is_file():
        loaded = json.loads(path.read_text())
        config |= loaded | loaded.get("image_processor", {})
    for key in ("image_mean", "image_std", "min_pixels", "max_pixels"):
        if key not in config:
            raise SystemExit(f"the processor configuration has no {key}")
    return config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path, help="a safetensors file or a directory")
    ap.add_argument("out", type=Path)
    ap.add_argument("--outtype", choices=("bf16", "f16", "f32"), default="bf16")
    ap.add_argument("--name", default="Hy4-flash")
    ap.add_argument("--gguf-py", type=Path)
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, str(args.gguf_py.expanduser()))
    import gguf  # noqa: PLC0415

    source = args.source.expanduser()
    directory = source if source.is_dir() else source.parent
    files = sorted(directory.glob("*.safetensors")) if source.is_dir() else [source]
    config = json.loads((directory / "config.json").read_text())
    vision = config["vision_config"]
    text = config.get("text_config", config)
    if vision.get("projector_type") != "rmsnorm_mlp_adapter":
        raise SystemExit(f"unsupported projector_type {vision.get('projector_type')!r}")
    for key, value in TOWER.items():
        if vision.get(key) != value:
            raise SystemExit(f"vision_config {key} is {vision.get(key)!r}, not {value}")
    if text.get("hidden_size", vision["out_hidden_size"]) != vision["out_hidden_size"]:
        raise SystemExit("the projector's width is not the text model's")
    pre = processor(directory)
    blocks = vision["num_hidden_layers"]
    src = read_safetensors(files)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.MMPROJ, blocks)

    ftype, matrix_type = {
        "bf16": (gguf.LlamaFileType.MOSTLY_BF16, gguf.GGMLQuantizationType.BF16),
        "f16": (gguf.LlamaFileType.MOSTLY_F16, gguf.GGMLQuantizationType.F16),
        "f32": (gguf.LlamaFileType.ALL_F32, gguf.GGMLQuantizationType.F32),
    }[args.outtype]
    # llama.cpp keeps the patch embedding and the projector's convs out of
    # BF16 (the Metal IM2COL path), in F16 only for an F16 file.
    conv_type = (
        gguf.GGMLQuantizationType.F16
        if args.outtype == "f16"
        else gguf.GGMLQuantizationType.F32
    )

    writer = gguf.GGUFWriter(str(args.out), "clip")
    writer.add_type(gguf.GGUFType.MMPROJ)
    writer.add_name(args.name)
    writer.add_file_type(ftype)
    writer.add_clip_has_vision_encoder(True)
    writer.add_vision_projection_dim(vision["out_hidden_size"])
    # There is no image_size: the position grid is max_image_size / patch_size.
    writer.add_vision_image_size(vision.get("max_image_size", 2048))
    writer.add_vision_patch_size(vision["patch_size"])
    writer.add_vision_embedding_length(vision["hidden_size"])
    writer.add_vision_feed_forward_length(vision["intermediate_size"])
    writer.add_vision_block_count(blocks)
    writer.add_vision_head_count(vision["num_attention_heads"])
    writer.add_vision_image_mean(pre["image_mean"])
    writer.add_vision_image_std(pre["image_std"])
    writer.add_clip_projector_type(PROJECTOR)
    writer.add_vision_use_gelu(True)
    # rms_norm_eps is also the LayerNorm eps of the encoder blocks.
    writer.add_vision_attention_layernorm_eps(vision.get("rms_norm_eps", 1e-5))
    writer.add_vision_spatial_merge_size(vision["spatial_merge_size"])
    writer.add_vision_min_pixels(int(pre["min_pixels"]))
    writer.add_vision_max_pixels(int(pre["max_pixels"]))
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    grid = vision.get("max_image_size", 2048) // vision["patch_size"]
    for name in sorted(src):
        values = src[name]
        # Row 0 of the position embedding is an unused CLS slot; the
        # reference resamples rows 1:.
        if "position_embedding" in name:
            if values.shape != (grid * grid + 1, vision["hidden_size"]):
                raise SystemExit(f"{name} has shape {values.shape}")
            values = values[1:]
        new = names.get_name(name, try_suffixes=(".weight", ".bias"))
        if new is None:
            raise SystemExit(f"{name} has no GGUF name")
        if values.ndim <= 1 or new.endswith("_norm.weight") or "position_embd" in new:
            kind = gguf.GGMLQuantizationType.F32
        elif new in ("v.patch_embd.weight", "mm.0.weight", "mm.2.weight"):
            kind = conv_type
        else:
            kind = matrix_type
        data = widen(values)
        if kind == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor(
                new,
                np.ascontiguousarray(values),
                raw_shape=values.shape,
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
        elif kind == gguf.GGMLQuantizationType.F16:
            writer.add_tensor(new, data.astype(np.float16))
        else:
            writer.add_tensor(new, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"{args.out}: {len(src)} tensors, {args.outtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
