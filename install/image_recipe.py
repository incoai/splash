"""The units that convert MiniMax-H3-Image (image.py) into the engine's
images (runtime/video/image), in an entry's layout:

  dit-<dit>/             per block, FastH3's int8 linears and norms
                         (fasth3.FASTH3_LAYOUT; the compression gate's rows
                         zero, as a spec's dense DiT has them) and its adaLN
                         table over the image timesteps (timesteps), by
                         fasth3.block unchanged; the fp16 q / k / v of the
                         QKFIX blocks; the patch projections and final layer
                         (io, the audio stream's tensors zero); the time
                         embedder, condition projection, final adaLN and
                         token refiner (prep, fasth3.prep unchanged); the six
                         per-step output heads (heads.safetensors); the
                         final layer's adaLN table of the image timesteps
                         (adaln.safetensors); manifest.json, which the pinned
                         DiT loader reads as FastH3's, with the image's
                         schedule under "image"
  vae/                   the image VAE's decoder, W8A8 as h3.py converts the
                         video VAE's (image_vae_dec.bin and its manifest)
  NOTICE                 the license's notice (families.H3_IMAGE.notice)

The release's transformer is read under its native names, with
fasth3.LoraStudent and no adapter, its fp32 modules kept fp32 (as a spec's
base is). Its QKFIX blocks are qkfix_blocks of its QK gains, which the
variant must name (families.ImageVariant.qkfix).
"""

from __future__ import annotations

import io
import json
import re

import numpy as np

from . import conversion, fasth3, h3, image, models
from .families import H3_IMAGE

# The decoder's width, heads and head width, its MLP width (ff.w1 is the
# gate and value, twice it), its layers, and its output (3 x 16 x 16 pixels
# of a latent token), as MiniMaxAI/MiniMax-H3-Image's vae/ holds them.
VAE_D, VAE_H, VAE_HD, VAE_F, VAE_LAYERS, VAE_OUT = 1024, 16, 64, 4096, 24, 768
VAE_I8 = ("qkv", "o", "1", "2")
VAE_FORMAT = "h3-image-vae-dec-w8-v1"
VAE_TILE, VAE_MIN_OVERLAP = 256, 64
VAE_ROPE_THETA, VAE_ROPE_RATIO = 100.0, 0.5
LATENT_CHANNELS, AUDIO_CHANNELS = 24, 32
# model::kVaeLatentMean and kVaeLatentStd (runtime/video/model/Latents.hpp),
# which the image VAE's config must equal: its latent space is the video
# VAE's.
LATENTS_MEAN = (
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
)  # fmt: skip
LATENTS_STD = (
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
)  # fmt: skip
# The decoder's output is un-normalised with ImageNet's mean and std
# (diffusers 875373ac, modular_pipelines/minimax_h3_image/decoders.py).
PIXEL_MEAN, PIXEL_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SCRATCH_ADALN, SCRATCH_VAE = ".image-adaln", ".image-vae"


# ---------------------------------------------------------------- the schedule
def timesteps(sigmas, reference):
    """The adaLN tables' timesteps, fp32: float32(1 - sigma) of each step's
    sigma (the last sigma ends the schedule), sorted, then the references'
    timestep. The engine computes t = 1 - sigma in fp32 and the official
    pipeline sigma = 1 - t (before_denoise.py:677-682): each sigma must
    survive the round trip."""
    one = np.float32(1.0)
    steps = [one - np.float32(s) for s in sigmas[:-1]]
    for sigma, t in zip(sigmas, steps):
        if one - t != np.float32(sigma):
            raise models.ModelError(
                f"the sigma {sigma} does not survive the fp32 timestep round trip"
            )
    return np.array(sorted(set(steps)) + [np.float32(reference)], np.float32)


def qkfix_blocks(gains):
    """The image recipe's QKFIX blocks of the blocks' QK gains (h3.qk_gain):
    those of gain above h3.QKFIX_GAIN, or, when none is, the block of the
    highest gain, as the pinned DiT loader needs one at least."""
    above = tuple(i for i, g in enumerate(gains) if g > h3.QKFIX_GAIN)
    return above or (int(np.argmax(np.asarray(gains, np.float64))),)


def check_configs(configs, steps):
    """Refuses a release whose configs (name -> parsed JSON: image.CONFIG,
    PDD_CONFIG, SCHEDULER, VAE_CONFIG) the recipe or the engine cannot run."""
    t, pdd = configs[image.CONFIG], configs[image.PDD_CONFIG]
    scheduler, vae = configs[image.SCHEDULER], configs[image.VAE_CONFIG]
    want = {"hidden_size": h3.D, "num_layers": h3.BLOCKS, "num_attention_heads": h3.H,
            "attention_head_dim": h3.HD, "ffn_hidden_size": h3.F, "latents_dim": LATENT_CHANNELS,
            "patch_size": [1, 2, 2]}  # fmt: skip
    for field, value in want.items():
        if t.get(field) != value:
            raise models.ModelError(
                f"{image.CONFIG}'s {field} is {t.get(field)}, not {value}"
            )
    if [float(s) for s in pdd.get("sigmas", ())] != list(H3_IMAGE.sigmas) or pdd.get(
        "num_inference_steps"
    ) != steps:
        raise models.ModelError(
            f"{image.PDD_CONFIG}'s schedule is not the {steps} steps of sigmas "
            f"{list(H3_IMAGE.sigmas)}"
        )
    if scheduler.get("euler_update_form") != "velocity" or scheduler.get(
        "shift_provided_sigmas", False
    ):
        raise models.ModelError(
            f"{image.SCHEDULER} is not the velocity Euler step on unshifted sigmas"
        )
    vit = vae.get("vit_decoder_kwargs", {})
    found = (vae.get("latent_channels"), vit.get("heads"), vit.get("dim_head"),
             vit.get("num_layers"), vit.get("rope_theta"), vit.get("rope_dim_ratio"),
             vae.get("vae_tile_size"), vae.get("vae_tile_overlap_min"),
             tuple(vae.get("latents_mean", ())), tuple(vae.get("latents_std", ())))  # fmt: skip
    want = (LATENT_CHANNELS, VAE_H, VAE_HD, VAE_LAYERS, VAE_ROPE_THETA, VAE_ROPE_RATIO,
            VAE_TILE, VAE_MIN_OVERLAP, LATENTS_MEAN, LATENTS_STD)  # fmt: skip
    if found != want or not vae.get("vit_decoder_2d"):
        raise models.ModelError(
            f"{image.VAE_CONFIG} is not the 2D ViT decoder of MiniMax-H3's latents "
            f"the engine runs: {found} is not {want}"
        )


# ---------------------------------------------------------------- the DiT
def final_adaln(src, st):
    """bf16 bits of the final layer's adaLN projection of st (bf16 bits of
    silu(temb) [T][2688]), [T][2 x 5376], in float64 as fasth3.adaln
    computes a block's, its weight read h3.ROWS rows at a time."""
    n, rows = src.rows("norm_out.linear.weight")
    b = src.get("norm_out.linear.bias").astype(np.float64)
    x = fasth3.from_bf16_bits(st).astype(np.float64)
    out = np.empty((len(x), n), np.uint16)
    for r0 in range(0, n, h3.ROWS):
        r1 = min(r0 + h3.ROWS, n)
        w = rows(r0, r1).astype(np.float64)
        out[:, r0:r1] = h3.bf16_bits((x @ w.T + b[r0:r1]).astype(np.float32))
    return out


def adaln_tables(src, table, st):
    """adaln.safetensors: the timesteps of the tables (adaln.image.table, F32
    [T]) and the final layer's table (adaln.image.final, BF16 [T][10752]);
    the blocks' tables are in their files."""
    tensors = {
        "adaln.image.table": ("F32", np.asarray(table, np.float32)),
        "adaln.image.final": ("BF16", final_adaln(src, st)),
    }
    return h3.safetensors_parts(tensors, {"format": "h3-image-adaln-v1"})


def patches(src):
    """io.safetensors (FL2VA's names), as fasth3.patches writes it: the patch
    projection and final layer, F32 but the final norm (BF16); the audio
    stream's, which the image DiT lacks and the pinned loader reads
    (DitWeights::loadIo), zero of their shapes."""
    out = {}
    for k, n in fasth3.IO.items():
        if k.startswith(("audio_", "final_layer.audio_")):
            continue
        v = src.get(n)
        out[k] = (
            ("BF16", h3.bf16_bits(v)) if k == "final_layer.norm.weight" else ("F32", v)
        )
    d = out["video_patch_proj.weight"][1].shape[0]
    for k, shape in (("audio_patch_proj.weight", (d, AUDIO_CHANNELS)), ("audio_patch_proj.bias", (d,)),
                     ("final_layer.audio_out.weight", (AUDIO_CHANNELS, d)),
                     ("final_layer.audio_out.bias", (AUDIO_CHANNELS,))):  # fmt: skip
        out[k] = ("F32", np.zeros(shape, np.float32))
    return h3.safetensors_parts(
        out, {"format": "h3-io-v1", "audio": "zero: no audio stream"}
    )


def heads(t):
    """heads.safetensors: the release's per-step output heads
    (pdd_fused_heads.safetensors video_out), their bytes as they are."""
    w, b = t["video_out.weight"], t["video_out.bias"]
    steps = len(H3_IMAGE.sigmas) - 1
    if (
        (w[0], b[0]) != ("F32", "F32")
        or w[1].shape[:2] != (steps, 96)
        or b[1].shape != (steps, 96)
    ):
        raise models.ModelError(
            f"{image.HEADS} does not hold {steps} F32 heads of 96 outputs: "
            f"{w[0]} {list(w[1].shape)}, {b[0]} {list(b[1].shape)}"
        )
    return h3.safetensors_parts(
        {"heads.weight": w, "heads.bias": b},
        {"format": "h3-image-heads-v1", "source": f"{image.HEADS} video_out"},
    )


def dit_manifest(name, variant, table, gains, src, source, vae):
    """The DiT's manifest.json: the keys the pinned loader checks as
    FastH3's (format, hadamard, qkfix.blocks), the image's under "image",
    and no "schedule", which the video engine's contract needs."""
    qk = {"blocks": {}, "qk": "fp16 x fp16 -> fp32 q/k/v GEMM (weights not rotated), fp32 QK-norm + RoPE epilogue",
          "attn": "fp16 Q.K + exact fp32 dot of the split dims (zeroed in the fp16 Q/K)",
          "rule": "blocks with max|norm_q * norm_k| > %g, else the block of the highest gain "
                  "(image_recipe.qkfix_blocks)" % h3.QKFIX_GAIN}  # fmt: skip
    for b in variant.qkfix:
        gain, gq, gk = fasth3.qk_gain(src, b)
        qk["blocks"][str(b)] = {"file": "qkfix-block%02d.safetensors" % b, "split": h3.qkfix_split_dims(gq, gk),
                                "gain": gain, "gq_max": float(np.abs(gq).max()), "gk_max": float(np.abs(gk).max())}  # fmt: skip
    layout = {k: list(v) for k, v in fasth3.FASTH3_LAYOUT.items()}
    layout["adaln.table"] = ["BF16", "[T][96768] bf16(W_bf16 . bf16(silu(temb(t))) + b) in float64 over "
                             "image.adaln.timesteps; rows [3 modalities][6][5376]"]  # fmt: skip
    timesteps = [float(x) for x in table]
    return h3.manifest({
        "format": fasth3.RECIPE, "variant": name, "source": source,
        "hadamard": {"group": h3.HAD_GROUP, "seed": h3.HAD_SEED, "signs": "splitmix64",
                     "out_signs": "0..7167 of the 14336 sequence"},
        "quant": "symmetric int8, per-output-row fp32 scale = absmax/127 (after rotation)",
        "layout": layout,
        "vsa": {"attention": "dense", "sparsity": 0.0,
                "compression_gate": "none (zero rows: the image DiT has no to_gate_compress)"},
        "files": {str(i): "fasth3-w8-block%02d.safetensors" % i for i in range(h3.BLOCKS)},
        "qk_gain": {str(i): g for i, g in enumerate(gains)},
        "qkfix": qk,
        "image": {
            "recipe": image.recipe_identity(), "source": source, "steps": variant.steps,
            "sigmas": [float(s) for s in H3_IMAGE.sigmas], "sampler": "euler-velocity",
            "heads": {"file": H3_IMAGE.heads, "weight": "heads.weight", "bias": "heads.bias"},
            "adaln": {"file": H3_IMAGE.adaln, "timesteps": timesteps,
                      "reference_timestep": timesteps[-1]},
            "vae": vae, "audio": "none",
        },
    })  # fmt: skip


# ---------------------------------------------------------------- the image VAE
def vae_globals(tensors):
    """The decoder's globals, as a part of its blob, as h3.vae_globals
    writes the video decoder's: post_quant_conv (1 x 1) folded into
    x_embedder in float64, the register tokens, the output norm, proj_out
    fp16, and the Hadamard signs of the decoder's widths."""
    get = tensors.get
    blob, g = h3.Blob(), {}
    we = get("decoder.x_embedder.weight").astype(np.float64)
    be = get("decoder.x_embedder.bias").astype(np.float64)
    wpq = get("post_quant_conv.weight").astype(np.float64)
    wpq = wpq.reshape(wpq.shape[0], wpq.shape[1])
    bpq = get("post_quant_conv.bias").astype(np.float64)
    g["we"] = blob.put((we @ wpq).astype(np.float32))
    g["be"] = blob.put((we @ bpq + be).astype(np.float32))
    reg = get("decoder.register_tokens")
    g["reg"] = blob.put(reg.reshape(-1, reg.shape[-1]))
    g["lnw"] = blob.put(get("decoder.norm_out.weight"))
    g["lnb"] = blob.put(get("decoder.norm_out.bias"))
    g["wp"] = blob.put(h3.f16(get("decoder.proj_out.weight"), "image VAE proj_out"))
    g["bp"] = blob.put(get("decoder.proj_out.bias"))
    g[f"sg{VAE_D}"] = blob.put(h3.had_signs(VAE_D))
    g[f"sg{VAE_F}"] = blob.put(h3.had_signs(VAE_F))
    return blob, g


def vae_layer(tensors, i):
    """Decoder layer i, as a part of its blob, as h3.vae_layer writes the
    video decoder's: the linears W8 (rotated, int8 rows, fp32 row scales
    q*), q / k / v rows reordered from per-head interleaved (h, part, d) to
    (part, h, d)."""
    get, p = tensors.get, f"decoder.transformer_blocks.{i}."
    perm = np.array([h * 3 * VAE_HD + part * VAE_HD + d
                     for part in range(3) for h in range(VAE_H) for d in range(VAE_HD)])  # fmt: skip
    blob, rec = h3.Blob(), {}
    for nm, w, b in (
        ("qkv", get(p + "attn.to_qkv.weight")[perm], get(p + "attn.to_qkv.bias")[perm]),
        ("o", get(p + "attn.to_out.weight"), get(p + "attn.to_out.bias")),
        ("1", get(p + "ff.w1.weight"), get(p + "ff.w1.bias")),
        ("2", get(p + "ff.w2.weight"), get(p + "ff.w2.bias")),
    ):
        q, s = h3.q8_rows(len(w), lambda r0, r1, w=w: w[r0:r1])
        rec["w" + nm], rec["q" + nm] = blob.put(q), blob.put(s)
        rec["b" + nm] = blob.put(b)
    for key, name in (("s1", "scale1"), ("s2", "scale2"), ("n1", "norm1.weight"),
                      ("n2", "norm2.weight")):  # fmt: skip
        rec[key] = blob.put(get(p + name))
    return blob, rec


def vae_units(stage, release):
    """The units converting the image VAE's decoder: its globals and each
    layer into scratch, then their blob and its manifest."""
    U, out = conversion.Unit, []
    vae = conversion.Source(release, image.VAE)
    decoder = (
        f"{image.VAE_DIR}/{image.VAE_FILES[0]}",
        f"{image.VAE_DIR}/{image.VAE_FILES[1]}",
    )
    global_names = ("decoder.x_embedder.", "post_quant_conv.", "decoder.register_tokens",
                    "decoder.norm_out.", "decoder.proj_out.")  # fmt: skip
    for number in range(1 + VAE_LAYERS):
        layer = number - 1
        paths = (f"{SCRATCH_VAE}/{number:02d}.bin", f"{SCRATCH_VAE}/{number:02d}.json")
        prefix = (
            global_names if number == 0 else (f"decoder.transformer_blocks.{layer}.",)
        )

        def part(t, layer=layer):
            blob, offsets = vae_globals(t) if layer < 0 else vae_layer(t, layer)
            return [blob.parts, h3.manifest(offsets)]

        name = "globals" if number == 0 else f"layer {layer}"
        out.append(U(f"image VAE decoder {name}", paths, h3.writes(paths, part),
                     h3.single(vae, lambda n, prefix=prefix: n.startswith(prefix)),
                     consumed_by=decoder[0]))  # fmt: skip

    def blob(_):
        shapes = {n: e["shape"] for n, e in vae.tensors.items()}
        out_channels = shapes["decoder.proj_out.weight"][0]
        man = {
            "format": VAE_FORMAT, "tag": "w8", "i8": sorted(VAE_I8), "had_seed": h3.HAD_SEED,
            "dims": {"latent": LATENT_CHANNELS, "width": VAE_D, "heads": VAE_H, "head_dim": VAE_HD,
                     "ffn": VAE_F, "layers": VAE_LAYERS, "out": out_channels,
                     "patch": int(round((out_channels // 3) ** 0.5)),
                     "registers": int(np.prod(shapes["decoder.register_tokens"][:-1]))},
            "tile": {"size": VAE_TILE, "min_overlap": VAE_MIN_OVERLAP},
            "latents_mean": list(LATENTS_MEAN), "latents_std": list(LATENTS_STD),
            "pixel_mean": list(PIXEL_MEAN), "pixel_std": list(PIXEL_STD),
            "rope": {"theta": VAE_ROPE_THETA, "ratio": VAE_ROPE_RATIO},
            "layers": [], "globals": {},
            "file": image.VAE, "src": _content_id(release, image.VAE),
        }  # fmt: skip
        parts, size = [], 0
        for number in range(1 + VAE_LAYERS):
            start = size + -size % 256
            part = stage / f"{SCRATCH_VAE}/{number:02d}.bin"
            parts.append((start - size, part))
            size = start + part.stat().st_size
            offsets = json.loads(
                (stage / f"{SCRATCH_VAE}/{number:02d}.json").read_text()
            )
            offsets = {k: v + start for k, v in offsets.items()}
            if number:
                man["layers"].append(offsets)
            else:
                man["globals"] = offsets
        man["bytes"] = size
        man["layer_keys"] = list(man["layers"][0])
        return [h3.concatenated(parts), h3.manifest(man)]

    return out + [
        U(
            "image VAE decoder",
            decoder,
            h3.writes(decoder, blob),
            discard=(SCRATCH_VAE,),
        )
    ]


def _content_id(repo, name):
    """A release file's content ID: its LFS SHA-256 the Hub lists, else its
    Hub cache blob's name."""
    if name in repo.sizes:
        return repo.sizes[name][1]
    return repo.file(name).resolve().name


# ---------------------------------------------------------------- units
def units(stage, name, variant, release):
    """The units converting the variant's entry (name, families.ImageVariant)
    into the staging folder stage from MiniMax's release (hub.Repository,
    listed)."""
    U, dit, writes = conversion.Unit, f"dit-{variant.dit}", h3.writes
    configs = {n: models.read_json(release.file(n)) for n in
               (image.CONFIG, image.PDD_CONFIG, image.SCHEDULER, image.VAE_CONFIG)}  # fmt: skip
    check_configs(configs, variant.steps)
    if not variant.qkfix or any(
        type(b) is not int or not 0 <= b < h3.BLOCKS for b in variant.qkfix
    ):
        raise models.ModelError(
            f"an image variant's qkfix names blocks 0 to {h3.BLOCKS - 1}"
        )
    table = timesteps(H3_IMAGE.sigmas, H3_IMAGE.reference_timestep)
    source = f"{release.name}@{release.revision} {image.TRANSFORMER.rstrip('/')}"
    index = models.read_json(release.file(image.INDEX))["weight_map"]
    shards = {
        f: conversion.Source(release, image.TRANSFORMER + f)
        for f in sorted(set(index.values()))
    }
    heads_source = conversion.Source(release, image.HEADS)
    # The image DiT has no VSA compression gate: a zero set_weight, as a
    # spec's dense base has one (fasth3.units), one array for every block.
    zeros = ("BF16", np.zeros((h3.H * h3.HD, h3.D), np.uint16))
    gates = {f"transformer_blocks.{i}.attn.to_gate_compress.set_weight": zeros for i in range(h3.BLOCKS)}  # fmt: skip

    def Src(t):
        # The release's fp32 modules (time embedder, patch projections,
        # output heads) stay fp32, as fasth3.units keeps a spec's base's.
        return fasth3.LoraStudent(t | gates, keep_f32=True)

    def reads(match):
        """The reads of the transformer's tensors whose names match."""

        def found():
            by_shard = {}
            for n in index:
                if match(n):
                    by_shard.setdefault(index[n], []).append(n)
            return [(shards[f], names) for f, names in by_shard.items()]

        return found

    temb, tables = f"{SCRATCH_ADALN}/temb.npy", f"{dit}/{H3_IMAGE.adaln}"
    manifest_path = f"{dit}/{H3_IMAGE.dit_manifest}"
    vae_manifest = f"{image.VAE_DIR}/{image.VAE_FILES[1]}"

    def manifest(t):
        src = Src(t)
        gains = [fasth3.qk_gain(src, i)[0] for i in range(h3.BLOCKS)]
        if (rule := qkfix_blocks(gains)) != tuple(variant.qkfix):
            raise models.ModelError(
                f"the QK gains of {source} give the QKFIX blocks {list(rule)}, not "
                f"{list(variant.qkfix)}: the variant {name} names them"
            )
        return [dit_manifest(name, variant, table, gains, src, source, vae_manifest)]

    def embedding(t):
        """bf16 silu(temb) of the tables' timesteps, as fasth3.silu_temb
        computes a video variant's."""
        data = io.BytesIO()
        np.save(data, fasth3.silu_temb(Src(t), table))
        return {temb: data.getvalue()}

    out = [
        # First: the QK gains decide the QKFIX blocks the block units write.
        U("manifest", (manifest_path,), writes((manifest_path,), manifest),
          reads(lambda n: re.fullmatch(r"blocks\.\d+\.attn\.[qk]_norm\.weight", n))),
        U("time embedding", (temb,), embedding, reads(lambda n: n.startswith("time_embedder.")),
          consumed_by=tables),
        U("prep inputs", (f"{dit}/prep.safetensors",),
          writes((f"{dit}/prep.safetensors",), lambda t: [fasth3.prep(Src(t), name, source)]),
          reads(lambda n: n.startswith(h3.PREP))),
        U("patch projections", (f"{dit}/io.safetensors",),
          writes((f"{dit}/io.safetensors",), lambda t: [patches(Src(t))]),
          reads(lambda n: n in h3.IO_KEYS)),
        U("output heads", (f"{dit}/{H3_IMAGE.heads}",),
          writes((f"{dit}/{H3_IMAGE.heads}",), lambda t: [heads(t)]),
          h3.single(heads_source, lambda n: n in ("video_out.weight", "video_out.bias"))),
    ]  # fmt: skip
    for i in range(h3.BLOCKS):
        paths = (f"{dit}/fasth3-w8-block{i:02d}.safetensors",)
        paths += (f"{dit}/qkfix-block{i:02d}.safetensors",) * (i in variant.qkfix)

        def convert(t, i=i):
            src = Src(t)
            st = np.load(stage / temb)
            qkv16 = (
                np.empty((3 * h3.H * h3.HD, h3.D), np.float16)
                if i in variant.qkfix
                else None
            )
            # No keyframe rows: the image table holds the references' row.
            tensors, _ = fasth3.block(src, i, st, st[:0], qkv16)
            files = [
                h3.safetensors_parts(
                    tensors, {"format": fasth3.RECIPE, "block": str(i)}
                )
            ]
            if qkv16 is not None:
                files.append(h3.qkfix_block(src, i, qkv16))
            return files

        out.append(U(f"block {i}", paths, writes(paths, convert),
                     reads(lambda n, i=i: n.startswith(f"blocks.{i}."))))  # fmt: skip

    def final(t):
        return [adaln_tables(Src(t), table, np.load(stage / temb))]

    out.append(U("adaLN tables", (tables,), writes((tables,), final),
                 reads(lambda n: n.startswith("final_layer.adaln_proj.")),
                 discard=(SCRATCH_ADALN,)))  # fmt: skip
    out += vae_units(stage, release)
    notice = (H3_IMAGE.notice + "\n").encode()
    out.append(U("notice", (image.NOTICE,), lambda _: {image.NOTICE: notice}))
    return out
