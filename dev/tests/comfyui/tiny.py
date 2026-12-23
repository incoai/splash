"""Files of small models with random weights, in the shapes by which ComfyUI knows each model.

Where a shape is fixed and large, only a few of a matrix's outputs are not zero, and the
file has holes that take no space for the rest.
"""

import json
import os
import shutil
import struct

import comfy.ldm.ideogram4.model
import comfy.ldm.lumina.controlnet
import comfy.ldm.lumina.model
import comfy.ldm.minimax.controlnet
import comfy.ldm.minimax.model
import comfy.ldm.qwen_image21.model as qwen
import comfy.ops
import comfy.quant_ops
import comfy.text_encoders.llama
import comfy.text_encoders.qwen3vl as qwen3vl
import torch
from safetensors.torch import load_file, save_file

HIDDEN, HEADS = 512, 4
MAKE = dict(
    device="meta", dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init
)
KEPT = 48  # outputs of a stretch of a large matrix


def write(path, shapes, config=None, stretches=1, seed=0, biases=True):
    """`shapes`: by name, of tensors of 16 bits; `stretches`: into how many the outputs of a large
    matrix are cut, each with a few that are not zero; `biases`: whether those are not zero."""
    random = torch.Generator().manual_seed(seed)
    header, end, parts = {}, 0, []
    for name, shape in shapes.items():
        size = 2 * torch.Size(shape).numel()
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [end, end + size],
        }
        parts.append((end, name, list(shape)))
        end += size
    if config:
        header["__metadata__"] = {"config": json.dumps({"transformer": config})}
    line = json.dumps(header).encode()
    with open(path, "wb") as file:
        file.write(len(line).to_bytes(8, "little") + line)
        for start, name, shape in parts:
            outputs, rest = shape[0], torch.Size(shape[1:])
            large = outputs * rest.numel() > 4 << 20
            cut = outputs // stretches
            for first in range(0, outputs, cut) if large else [0]:
                count = min(KEPT, cut) if large else outputs
                values = (
                    torch.randn(count, *rest, generator=random)
                    / max(rest.numel(), 1) ** 0.5
                )
                if len(shape) == 1:  # a norm's
                    values = 1 + 0.1 * torch.randn(count, generator=random)
                    values *= biases or not name.endswith(".bias")
                if name.endswith("rope.inv_freq"):  # as the real one's
                    values = 10 ** (-torch.arange(count) / 4)
                file.seek(8 + len(line) + start + 2 * first * rest.numel())
                file.write(values.to(torch.bfloat16).view(torch.int16).numpy())
        file.truncate(8 + len(line) + end)


def shapes(model):
    return {name: tuple(tensor.shape) for name, tensor in model.state_dict().items()}


def qwen_image(path):
    model = qwen.QwenImage21Transformer2DModel(
        num_layers=4, num_attention_heads=HEADS, **MAKE
    )
    write(path, shapes(model))


def qwen_control(path):
    model = qwen.QwenImage21FunControl(
        num_blocks=2, inner_dim=HIDDEN, attention_head_dim=128, **MAKE
    )
    write(path, shapes(model), seed=1)


# How ComfyUI names a format in a file, its layout, and what this is told.
FORMATS = {
    "int8": (
        {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
        "TensorWiseINT8Layout",
        {"per_channel": True, "convrot": True},
    ),
    "fp8": ({"format": "float8_e4m3fn"}, "TensorCoreFP8E4M3Layout", {}),
    "nvfp4": ({"format": "nvfp4"}, "TensorCoreNVFP4Layout", {}),
}


def quantized(path, kind, numbers=False):
    """The same model with its blocks' projections in another format, as published files have them;
    `numbers`: and beside it, in fp32, the numbers that it stands for."""
    config, layout, more = FORMATS[kind]
    layout = getattr(comfy.quant_ops, layout)
    made, meant = {}, {}
    for name, tensor in load_file(path).items():
        if not name.startswith("transformer_blocks.") or tensor.dim() < 2:
            made[name], meant[name] = tensor, tensor.float()
            continue
        values, params = layout.quantize(tensor.float(), **more)
        meant[name] = layout.dequantize(values, params).contiguous()
        for end, stored in layout.state_dict_tensors(values, params).items():
            made[name + end] = stored.contiguous()
        module = name.removesuffix(".weight")
        made[f"{module}.comfy_quant"] = torch.tensor(
            list(json.dumps(config).encode()), dtype=torch.uint8
        )
    save_file(made, path.with_name(f"{path.stem}-{kind}.safetensors"))
    if numbers:
        save_file(meant, path.with_name(f"{path.stem}-{kind}-numbers.safetensors"))


def write_gguf(path, tensors, architecture, **about):
    """`tensors`: by name, the number of a type of GGUF's, the shape, and the bytes; `about`: whole
    numbers that the header says besides."""

    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()

    header, data = b"", b""
    for name, (kind, shape, stored) in tensors.items():
        sides = struct.pack(f"<I{len(shape)}Q", len(shape), *reversed(shape))
        header += text(name) + sides + struct.pack("<IQ", kind, len(data))
        data += stored + bytes(-len(stored) % 32)
    says = text("general.architecture") + struct.pack("<I", 8) + text(architecture)
    for name, number in about.items():
        says += text(name) + struct.pack("<II", 4, number)
    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1 + len(about)) + says + header
    )
    path.write_bytes(header + bytes(-len(header) % 32) + data)


def gguf(path, to):
    """The same model with its blocks' projections in GGUF's Q8_0, and beside it, as
    safetensors, the numbers that it stands for."""
    stored, numbers = {}, {}
    for name, tensor in load_file(path).items():
        kind, tensor = 30, tensor.to(torch.bfloat16)  # as it is
        held = tensor.view(torch.uint8)
        if name.startswith("transformer_blocks.") and tensor.dim() == 2:
            blocks, kind = tensor.float().reshape(-1, 32), 8
            scale = (blocks.abs().amax(-1, keepdim=True) / 127).half()
            codes = blocks / scale.float().where(scale > 0, 1.0)
            codes = codes.round().clamp(-127, 127).to(torch.int8)
            tensor = (scale.to(torch.bfloat16) * codes).view(tensor.shape)
            held = torch.cat([scale.view(torch.uint8), codes.view(torch.uint8)], -1)
        numbers[name] = tensor
        stored[name] = kind, tensor.shape, held.contiguous().numpy().tobytes()
    write_gguf(path.with_name(f"{to}.gguf"), stored, "qwen_image")
    save_file(numbers, path.with_name(f"{to}.safetensors"))


def z_image(path):
    model = comfy.ldm.lumina.model.NextDiT(
        in_channels=16,
        dim=3840,
        cap_feat_dim=2560,
        n_layers=2,
        qk_norm=True,
        n_heads=30,
        n_kv_heads=30,
        axes_dims=[32, 48, 48],
        axes_lens=[1536, 512, 512],
        rope_theta=256.0,
        ffn_dim_multiplier=8.0 / 3.0,
        z_image_modulation=True,
        time_scale=1000.0,
        pad_tokens_multiple=32,
        **MAKE,
    )
    write(path, shapes(model), stretches=3)


def z_image_control(path):
    model = comfy.ldm.lumina.controlnet.ZImage_Control(
        n_control_layers=3, additional_in_dim=17, refiner_control=True, **MAKE
    )
    write(path, shapes(model), stretches=3, seed=1)


def ideogram(path):
    model = comfy.ldm.ideogram4.model.Ideogram4Transformer2DModel(
        num_layers=2, ref_in_channels=512, **MAKE
    )
    write(path, shapes(model), stretches=3)


def _h3(kind, config=None, **more):
    model = kind(
        hidden_size=HIDDEN,
        num_layers=4,
        num_attention_heads=HEADS,
        ffn_hidden_size=1536,
        adaln_curve_grid=64,
        time_embed_dim=8,
        **more,
        **MAKE,
    )
    return shapes(model)


def minimax_video(path):
    write(path, _h3(comfy.ldm.minimax.model.MiniMaxH3Model))


def minimax_image(path):
    config = {"pdd_steps": 3, "pdd_sigmas": [1.0, 0.85, 0.5, 0.0]}
    write(path, _h3(comfy.ldm.minimax.model.MiniMaxH3ImageModel, **config), config)


def minimax_control(path):
    model = comfy.ldm.minimax.controlnet.MiniMaxH3FunControl(
        injection_layers=(0, 2),
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        ffn_hidden_size=1536,
        time_embed_dim=8,
        use_adaln_curves=True,
        **MAKE,
    )
    metadata = {
        "minimax_h3_fun_controlnet": "adaln_basis",
        "control_blocks_places": "[0, 2]",
    }
    write(path, shapes(model), seed=1)
    _add(path, metadata)


def qwen_3(path):
    """The text encoder of Z-Image, whose size ComfyUI knows and does not read."""
    model = comfy.text_encoders.llama.Qwen3_4B(
        {}, torch.bfloat16, "meta", comfy.ops.disable_weight_init
    )
    write(path, shapes(model))


def qwen_3_vl(path):
    """The words and the vision tower of Qwen-Image-2.1's text encoder. ComfyUI misses its layers
    as they run, and not before."""
    kind = qwen3vl._make_qwen3vl_model("qwen3vl_8b", qwen3vl.Qwen3VL)
    model = kind({}, torch.bfloat16, "meta", comfy.ops.disable_weight_init)
    named = {
        name.replace("visual.", "model.visual.", 1): shape
        for name, shape in shapes(model).items()
        if not name.startswith("model.layers.")
    }
    write(path, named, biases=False)  # beside which little of a picture would be left


def _add(path, metadata):
    data = path.read_bytes()
    size = int.from_bytes(data[:8], "little")
    line = json.dumps(
        json.loads(data[8 : 8 + size]) | {"__metadata__": metadata}
    ).encode()
    path.write_bytes(len(line).to_bytes(8, "little") + line + data[8 + size :])


def make(
    models, wanted=("qwen", "z", "ideogram", "h3", "h3-image", "text"), numbers=False
):
    """Those of a models folder of ComfyUI's that some tests want. All take 0.7 GB, and the
    `numbers` of the quantized ones 0.2 GB more."""
    if shutil.disk_usage(models).free < 9e9:
        raise SystemExit("less than 9 GB of disk are free")
    for name in ("diffusion_models", "model_patches", "loras", "text_encoders", "vae"):
        os.makedirs(models / name, exist_ok=True)
    folder, patches = models / "diffusion_models", models / "model_patches"
    qwen_image(folder / "qwen.safetensors")
    for kind in FORMATS:
        quantized(folder / "qwen.safetensors", kind, numbers)
    gguf(folder / "qwen.safetensors", "qwen-gguf")
    qwen_control(patches / "qwen.safetensors")
    save_file({"a.weight": torch.ones(4, 4)}, folder / "other.safetensors")
    more = {
        "z": [(z_image, folder / "z-image"), (z_image_control, patches / "z-image")],
        "ideogram": [(ideogram, folder / "ideogram")],
        "h3": [(minimax_video, folder / "h3"), (minimax_control, patches / "h3")],
        "h3-image": [(minimax_image, folder / "h3-image")],
        "text": [
            (qwen_3, models / "text_encoders/qwen3-4b"),
            (qwen_3_vl, models / "text_encoders/qwen3vl-8b"),
        ],
    }
    for name in wanted:
        for write_, path in more.get(name, ()):
            write_(path.with_name(f"{path.name}.safetensors"))
