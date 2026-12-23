"""Runs workflows of ComfyUI's own nodes twice, by ComfyUI's loader and by this plugin's, and
says for each which way the plugin took and how far the two latents are apart.

    COMFYUI/.venv/bin/python dev/tests/comfyui/survey.py COMFYUI [--table] [--part=2/9] [WORDS OF A CASE ...]

With the reference engine, which computes with ComfyUI's own layers, they are the same but
for rounding where the plugin tells the engine all there is to know. --table writes the
table that docs/comfyui.md has. LISTENING_TO names Splash's own engine, to take in its place: it
rounds as it does, so that its latents are further apart.
"""

import collections
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import server
from server import ComfyUI, node

CASES = []  # model, what it is about, what it does to a graph
ENGINE = os.environ.get("LISTENING_TO")  # Splash's own
FAR = 0.02 if ENGINE else 2e-3  # latents that are further apart are wrong
# On a Mac's GPU ComfyUI's own VAE is 6.7 % from itself in fp32, and Splash's 2.7 %.
FAR_IN_PIXELS = 0.04 if ENGINE else FAR
# Qwen's release rounds a level to 16 bits, as the engine does and ComfyUI on a GPU, but not
# on the CPU: so with the engine all levels are such that this leaves them as they are.
LEVELS = "1.0, 0.5, 0.25, 0" if ENGINE else "1.0, 0.8, 0.45, 0"


def case(models, name):
    def add(change):
        for model in models.split():
            CASES.append((model, name, change))
        return change

    return add


class Graph:
    """A workflow of one model, from nothing to a latent."""

    # Of each model: its file, the prompt's width, the shape of its latent and the most of it.
    MODELS = {
        "qwen": ("qwen", 4096, [1, 64, 12, 16]),
        "int8": ("qwen-int8", 4096, [1, 64, 12, 16]),
        "gguf": ("qwen-gguf", 4096, [1, 64, 12, 16]),
        "fp8": ("qwen-fp8", 4096, [1, 64, 12, 16]),
        "nvfp4": ("qwen-nvfp4", 4096, [1, 64, 12, 16]),
        "z": ("z-image", 2560, [1, 16, 16, 24]),
        "ideogram": ("ideogram", 53248, [1, 128, 8, 10]),
        "h3": ("h3", 5120, (128, 96, 22)),
        "h3-image": ("h3-image", 5120, [1, 24, 1, 6, 8]),
    }

    def __init__(self, model, splash):
        self.model, self.splash, self.nodes = model, splash, {}
        file, self.width, self.shape = self.MODELS[model]
        self.last = self.load(file)
        self.yes = self.add(
            "SplashTestConditioning", tokens=11, width=self.width, seed=1
        )
        self.no = self.add(
            "SplashTestConditioning", tokens=11, width=self.width, seed=2
        )
        self.cfg, self.levels, self.sampler, self.noise = 1.0, LEVELS, "euler", 7
        self.latent = self.sigmas = self.guider = self.sampled = self.saved = None
        self.net = None  # the file of a ControlNet, if not the model's own
        self.flawed = False  # whether that is as version 2.0 of Z-Image's

    def add(self, kind, **inputs):
        name = f"{len(self.nodes)}"
        self.nodes[name] = node(kind, **inputs)
        return [name, 0]

    def load(self, file):
        if self.splash:
            # ComfyUI has no loader for a GGUF, and gets the numbers that it stands for.
            kind = "gguf" if file.endswith("gguf") else "safetensors"
            return self.add("SplashModelLoader", model_name=f"{file}.{kind}")
        return self.add(
            "UNETLoader", unet_name=f"{file}.safetensors", weight_dtype="default"
        )

    def patch(self, kind, **inputs):
        """A node that takes the MODEL and gives another."""
        self.last = self.add(kind, model=self.last, **inputs)

    def lora(self, name, strength=1.0, kind="LoraLoaderModelOnly"):
        self.patch(
            kind, lora_name=f"{self.model}-{name}.safetensors", strength_model=strength
        )

    def by_numbers(self):
        """Has ComfyUI compute with the numbers that stored weights stand for, in fp32, where the
        engine is Splash's. What it makes of the file itself is no measure of plain LoRAs: it rounds
        the sum of a weight and its LoRAs to the file's format again, with random numbers, and the
        engine adds them beside the weight. For NVFP4 that rounding is 8 % of the latent, and the
        engine 0.2 % from the sum."""
        if ENGINE and not self.splash and self.model in ("int8", "fp8", "nvfp4"):
            file = f"{self.MODELS[self.model][0]}-numbers.safetensors"
            self.nodes["0"]["inputs"]["unet_name"] = file

    def values(self, **values):
        self.yes = self.add(
            "SplashTestValues", conditioning=self.yes, values=json.dumps(values)
        )

    def empty(self, seed=0):
        if self.model == "h3":
            width, height, length = self.shape
            return self.add(
                "EmptyMiniMaxH3LatentAV", width=width, height=height, length=length
            )
        return self.add("SplashTestLatent", shape=json.dumps(self.shape), seed=seed)

    def finish(self):
        if self.saved:
            return self.nodes
        if self.sampled:
            self.add("SplashTestSave", latent=self.sampled)
            return self.nodes
        if not self.guider:
            self.guider = self.add(
                "CFGGuider",
                model=self.last,
                positive=self.yes,
                negative=self.no,
                cfg=self.cfg,
            )
        sigmas = self.sigmas or self.add("ManualSigmas", sigmas=self.levels)
        if ENGINE:
            sigmas = self.add("SplashTestLevels", sigmas=sigmas)
        sampled = self.add(
            "SamplerCustomAdvanced",
            noise=self.add("RandomNoise", noise_seed=self.noise),
            guider=self.guider,
            sampler=self.add("KSamplerSelect", sampler_name=self.sampler),
            sigmas=sigmas,
            latent_image=self.latent or self.empty(),
        )
        self.add("SplashTestSave", latent=sampled)
        return self.nodes


class Prompt(Graph):
    """A workflow from nothing to a prompt's states."""

    FILES = {
        "qwen3-4b": ("qwen3-4b.safetensors", "lumina2"),
        "qwen3vl-8b": ("qwen3vl_8b_int8_convrot.safetensors", "qwen_image"),
    }

    def __init__(self, model, splash):
        self.model, self.splash, self.nodes = model, splash, {}
        name, kind = self.FILES[model]
        more = {} if splash else {"device": "default"}
        self.clip = self.add(
            "SplashCLIPLoader" if splash else "CLIPLoader",
            clip_name=name,
            type=kind,
            **more,
        )
        self.text = "1 2 3 (4 5:1.4) 6, embedding:nothing"  # of words that are not all zero in tiny files
        self.made = self.saved = None

    def finish(self):
        self.made = self.made or self.add(
            "CLIPTextEncode", clip=self.clip, text=self.text
        )
        self.add("SplashTestSave", conditioning=self.made)
        return self.nodes


ALL, FEW = "qwen z ideogram h3 h3-image", "qwen z h3"
STORED = "int8 fp8 nvfp4 gguf"  # Qwen's weights as others publish them


# What a workflow always has.


@case(f"{ALL} {STORED}", "a prompt")
def _(g):
    pass


@case("qwen z ideogram h3", "CFG, prompts of one length and of two")
def _(g):
    g.cfg = 3.0
    if g.model != "z":
        g.no = g.add("SplashTestConditioning", tokens=17, width=g.width, seed=2)


@case("ideogram", "no text at all for the negative")
def _(g):
    g.cfg, g.no = 3.0, g.add("SplashTestConditioning", tokens=0, width=g.width, seed=2)


@case("z ideogram h3-image", "ConditioningZeroOut, CFGOverride, FluxGuidance")
def _(g):
    g.no = g.add("ConditioningZeroOut", conditioning=g.yes)
    g.yes = g.add("FluxGuidance", conditioning=g.yes, guidance=3.5)
    g.cfg = 3.0
    g.patch("CFGOverride", cfg=1.5, start_percent=0.5, end_percent=1.0)


@case("qwen z", "KSampler")
def _(g):
    if ENGINE:
        g.patch("ModelSamplingAuraFlow", shift=1.0)  # its levels are 1 and 0.5
    g.sampled = g.add(
        "KSampler",
        model=g.last,
        seed=7,
        steps=2 if ENGINE else 4,
        cfg=3.0,
        sampler_name="euler",
        scheduler="simple",
        positive=g.yes,
        negative=g.no,
        latent_image=g.empty(),
        denoise=1.0,
    )


for sampler, scheduler in (
    ("heun", "simple"),
    ("dpmpp_2m_sde", "beta"),
    ("lcm", "sgm_uniform"),
    ("res_multistep", "karras"),
):

    @case("qwen z", f"KSamplerSelect {sampler}, BasicScheduler {scheduler}")
    def _(g, sampler=sampler, scheduler=scheduler):
        g.sampler = sampler
        g.sigmas = g.add(
            "BasicScheduler", model=g.last, scheduler=scheduler, steps=4, denoise=1.0
        )


@case("h3 h3-image", "BasicScheduler, 2 steps and 5")
def _(g):
    g.sigmas = g.add(
        "BasicScheduler",
        model=g.last,
        scheduler="simple",
        steps=2 if g.model == "h3" else 5,
        denoise=1.0,
    )


@case("qwen z ideogram", "an odd size and a batch of 2")
def _(g):
    sides = {"qwen": (13, 17), "z": (17, 23), "ideogram": (7, 9)}[g.model]
    g.shape = [2, g.shape[1], *sides]


@case("qwen z", "an image to start from (denoise 0.6)")
def _(g):
    g.latent = g.empty(seed=3)
    g.sigmas = g.add(
        "BasicScheduler", model=g.last, scheduler="simple", steps=4, denoise=0.6
    )


def masked(g, seed=3):
    width, height = 64, 48
    left = g.add("SolidMask", value=1.0, width=width // 2, height=height)
    whole = g.add("SolidMask", value=0.0, width=width, height=height)
    return g.add(
        "MaskComposite", destination=whole, source=left, x=0, y=0, operation="add"
    )


@case("qwen z ideogram h3 h3-image", "SetLatentNoiseMask (inpainting)")
def _(g):
    g.latent = g.add("SetLatentNoiseMask", samples=g.empty(seed=3), mask=masked(g))


@case("qwen", "DifferentialDiffusion")
def _(g):
    g.patch("DifferentialDiffusion")
    g.latent = g.add("SetLatentNoiseMask", samples=g.empty(seed=3), mask=masked(g))


@case("qwen z", "ConditioningSetArea, SetMask, SetTimestepRange, Combine")
def _(g):
    if (
        g.model == "qwen"
    ):  # whose keys, kept for more than two conditionings, end in an error of ComfyUI's
        g.patch("QwenImage21Cache", device="off", dtype="default")
    other = g.add("SplashTestConditioning", tokens=11, width=g.width, seed=5)
    corner = g.add(
        "ConditioningSetArea",
        conditioning=other,
        width=64,
        height=64,
        x=0,
        y=0,
        strength=0.7,
    )
    late = g.add(
        "ConditioningSetTimestepRange",
        conditioning=g.add(
            "ConditioningSetMask",
            conditioning=other,
            mask=masked(g),
            strength=0.5,
            set_cond_area="default",
        ),
        start=0.3,
        end=1.0,
    )
    g.yes = g.add(
        "ConditioningCombine",
        conditioning_1=g.add(
            "ConditioningCombine", conditioning_1=g.yes, conditioning_2=corner
        ),
        conditioning_2=late,
    )


@case("qwen", "two reference images (reference_latents, image_slots)")
def _(g):
    g.values(
        reference_latents=[
            {"random": [1, 64, 8, 6], "seed": 3},
            {"random": [1, 64, 4, 10], "seed": 4},
        ],
        image_slots=[3],
    )


@case("ideogram", "two reference images (ReferenceLatent)")
def _(g):
    for seed, sides in ((3, [6, 8]), (4, [5, 3])):
        latent = g.add(
            "SplashTestLatent", shape=json.dumps([1, 128, *sides]), seed=seed
        )
        g.yes = g.add("ReferenceLatent", conditioning=g.yes, latent=latent)


@case("z", "reference images (Z-Image Omni)")
def _(g):
    g.values(reference_latents=[{"random": [1, 16, 16, 16], "seed": 3}])


@case("h3-image", "a reference image, tokens that show it")
def _(g):
    tags = [1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    image = {
        "kind": "image",
        "latent_h": 4,
        "latent_w": 6,
        "latent": {"random": [1, 24, 1, 4, 6], "seed": 3},
    }
    g.values(minimax_refs=[image], minimax_token_tags={"tensor": tags})


@case("h3", "keyframes, a clip and a sound to go by (AddGuide)")
def _(g):
    g.values(
        minimax_keyframes=[
            {
                "resolved_frame_index": 0,
                "latent": {"random": [1, 24, 1, 6, 8], "seed": 3},
            },
            {
                "resolved_frame_index": 17,
                "latent": {"random": [1, 24, 2, 6, 8], "seed": 4},
                "audio_latent": {"random": [1, 32, 2, 5], "seed": 5},
            },
        ]
    )


@case("h3", "references: an image, a video with its sound, a sound")
def _(g):
    g.values(
        minimax_refs=[
            {
                "kind": "image",
                "latent_h": 4,
                "latent_w": 6,
                "latent": {"random": [1, 24, 1, 4, 6], "seed": 3},
            },
            {
                "kind": "video_audio",
                "latent_h": 4,
                "latent_w": 4,
                "latent_t": 2,
                "ref_audio_t": 9,
                "latent": {"random": [1, 24, 2, 4, 4], "seed": 4},
                "audio_latent": {"random": [1, 32, 2, 9], "seed": 5},
            },
            {
                "kind": "audio",
                "ref_audio_t": 6,
                "audio_latent": {"random": [1, 32, 2, 6], "seed": 6},
            },
        ]
    )


@case("h3", "ContextWindowsManual")
def _(g):
    g.shape = (128, 96, 56)
    g.patch(
        "ContextWindowsManual",
        context_length=7,
        context_overlap=2,
        context_schedule="standard_static",
        context_stride=1,
        closed_loop=False,
        fuse_method="pyramid",
        dim=2,
        freenoise=False,
        cond_retain_index_list="",
        split_conds_to_windows=False,
        latent_retain_index_list="",
        causal_window_fix=True,
    )


@case("h3", "MiniMaxH3SigmaShift")
def _(g):
    g.patch("MiniMaxH3SigmaShift", shift_video=9.0, shift_audio=4.0)
    g.sigmas = g.add(
        "BasicScheduler", model=g.last, scheduler="simple", steps=3, denoise=1.0
    )


# Guidance and schedules.


@case("qwen z", "ModelSamplingFlux, ModelSamplingAuraFlow")
def _(g):
    if g.model == "z":
        g.patch("ModelSamplingAuraFlow", shift=5.0)
    else:
        g.patch(
            "ModelSamplingFlux", max_shift=1.15, base_shift=0.5, width=256, height=192
        )
    g.sigmas = g.add(
        "BasicScheduler", model=g.last, scheduler="simple", steps=4, denoise=1.0
    )


GUIDANCE = {
    "RescaleCFG": dict(multiplier=0.7),
    "APG": dict(eta=1.0, norm_threshold=5.0, momentum=0.0),
    "CFGZeroStar": {},
    "CFGNorm": dict(strength=1.0),
    "TCFG": {},
    "Mahiro": {},
    "FreSca": dict(scale_low=1.0, scale_high=1.25, freq_cutoff=4),
    "Epsilon Scaling": dict(scaling_factor=1.005),
}


@case(
    "qwen",
    "RescaleCFG, APG, CFGZeroStar, CFGNorm, TCFG, Mahiro, FreSca, EpsilonScaling",
)
def _(g):
    g.cfg = 3.0
    for kind, inputs in GUIDANCE.items():
        g.patch(kind, **inputs)


@case("qwen", "PerpNegGuider")
def _(g):
    empty = g.add("SplashTestConditioning", tokens=5, width=g.width, seed=9)
    g.guider = g.add(
        "PerpNegGuider",
        model=g.last,
        positive=g.yes,
        negative=g.no,
        empty_conditioning=empty,
        cfg=3.0,
        neg_scale=1.0,
    )


@case("qwen h3", "DualModelGuider, two MODELs of one file")
def _(g):
    other = g.add(
        "LoraLoaderModelOnly",
        model=g.last,
        lora_name=f"{g.model}-plain.safetensors",
        strength_model=0.5,
    )
    g.guider = g.add(
        "DualModelGuider",
        model=g.last,
        positive=g.yes,
        cfg=3.0,
        model_negative=other,
        negative=g.no,
    )


for kind in ("EasyCache", "LazyCache"):

    @case("qwen z", kind)
    def _(g, kind=kind):
        times = dict(start_percent=0.15, end_percent=0.95)
        g.patch(kind, reuse_threshold=0.9, verbose=False, **times)
        g.levels = "1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0"


@case("qwen h3", "SkipLayerGuidanceDiT")
def _(g):
    g.cfg = 3.0
    g.patch(
        "SkipLayerGuidanceDiT",
        double_layers="1, 2",
        single_layers="1, 2",
        scale=2.0,
        start_percent=0.0,
        end_percent=1.0,
        rescaling_scale=0.0,
    )


@case("qwen", "SkipLayerGuidanceDiTSimple")
def _(g):
    g.cfg = 3.0
    g.patch(
        "SkipLayerGuidanceDiTSimple",
        double_layers="1",
        single_layers="1",
        start_percent=0.0,
        end_percent=1.0,
    )


@case("qwen z", "PerturbedAttentionGuidance (of UNets; nothing happens)")
def _(g):
    g.cfg = 3.0
    g.patch("PerturbedAttentionGuidance", scale=3.0)


@case("qwen", "NAGuidance (nothing happens here)")
def _(g):
    g.patch("NAGuidance", nag_scale=5.0, nag_alpha=0.5, nag_tau=1.5)


@case("qwen", "UNetSelfAttentionMultiply, FreeU_V2, PatchModelAddDownscale (of UNets)")
def _(g):
    g.patch("UNetSelfAttentionMultiply", q=1.1, k=1.0, v=1.0, out=1.0)
    g.patch("FreeU_V2", b1=1.3, b2=1.4, s1=0.9, s2=0.2)
    g.patch(
        "PatchModelAddDownscale",
        block_number=3,
        downscale_factor=2.0,
        start_percent=0.0,
        end_percent=0.35,
        downscale_after_skip=True,
        downscale_method="bicubic",
        upscale_method="bicubic",
    )


@case("qwen", "HyperTile")
def _(g):
    g.patch("HyperTile", tile_size=256, swap_size=2, max_depth=0, scale_depth=False)


@case("qwen", "TomePatchModel")
def _(g):
    g.patch("TomePatchModel", ratio=0.3)


# What changes the model itself.


@case(f"{ALL} {STORED}", "LoRA (LoraLoaderModelOnly, two in a row)")
def _(g):
    g.by_numbers()
    g.lora("plain", 0.8)
    g.lora("parts", -0.5)


for kind in ("lokr", "loha", "glora", "oft", "boft", "dora", "norms", "set", "alone"):
    title = {
        "norms": "a LoRA with differences of norms and biases",
        "set": "a LoRA with whole new weights (set_weight)",
        "alone": "LoKr beside a plain LoRA",
        "lokr": "LoKr",
        "loha": "LoHa",
        "dora": "DoRA",
        "glora": "GLoRA",
    }.get(kind, kind.upper())

    @case(f"qwen {STORED}" if kind in ("lokr", "dora") else "qwen", title)
    def _(g, kind=kind):
        if kind == "alone":
            g.lora("plain", 0.8)
        g.lora("lokr" if kind == "alone" else kind, 0.7)


@case("z h3", "LoKr")
def _(g):
    g.lora("lokr", 0.7)


@case("h3", "a LoRA that gives the model output heads for 3 steps")
def _(g):
    g.lora("heads", 1.0)


@case(FEW, "LoraLoaderBypassModelOnly, beside a plain LoRA")
def _(g):
    g.lora("parts", -0.5)
    g.lora("plain", 0.8, "LoraLoaderBypassModelOnly")


@case("qwen z h3", "LoraLoaderBypassModelOnly beside a pack's patch between the blocks")
def _(g):
    g.lora("plain", 0.8, "LoraLoaderBypassModelOnly")
    how = "replaces a block and scales what it makes"
    g.patch("SplashTestPatch", how="looks at every block" if g.model == "z" else how)


@case("qwen", "LoraLoaderBypassModelOnly with DoRA")
def _(g):
    g.lora("dora", 0.8, "LoraLoaderBypassModelOnly")


@case(f"qwen {STORED} h3", "ModelMergeSimple")
def _(g):
    other = g.add(
        "LoraLoaderModelOnly",
        model=g.load(Graph.MODELS[g.model][0]),
        lora_name=f"{g.model}-plain.safetensors",
        strength_model=1.0,
    )
    g.last = g.add("ModelMergeSimple", model1=g.last, model2=other, ratio=0.4)


@case("qwen", "ModelMergeSubtract, ModelMergeAdd")
def _(g):
    second = g.load("qwen-int8")
    less = g.add("ModelMergeSubtract", model1=second, model2=g.last, multiplier=1.0)
    g.last = g.add("ModelMergeAdd", model1=g.last, model2=less)


@case("qwen h3", "CreateHookLoraModelOnly with keyframes (weight hooks)")
def _(g):
    late = g.add("CreateHookKeyframe", strength_mult=0.3, start_percent=0.5)
    hook = g.add(
        "CreateHookLoraModelOnly",
        lora_name=f"{g.model}-plain.safetensors",
        strength_model=0.8,
    )
    hook = g.add("SetHookKeyframes", hooks=hook, hook_kf=late)
    g.yes = g.add(
        "ConditioningSetProperties",
        cond_NEW=g.yes,
        hooks=hook,
        strength=1.0,
        set_cond_area="default",
    )
    g.cfg = 3.0


@case(FEW, "LoadLoraModel (a stack)")
def _(g):
    rows = {}
    for i, (name, strength) in enumerate((("plain", 0.8), ("parts", -0.5))):
        rows |= {
            f"loras.{i}.lora_name": f"{g.model}-{name}.safetensors",
            f"loras.{i}.strength": strength,
            f"loras.{i}.enabled": True,
        }
    g.patch("LoadLoraModel", **rows)


@case(f"qwen {STORED}", "ModelSave of a merged MODEL")
def _(g):
    g.lora("lokr", 0.7)
    g.saved = g.add("ModelSave", model=g.last, filename_prefix="splash-saved")


@case("qwen", "ModelMergeSubtract, LoraSave (a LoRA extracted)")
def _(g):
    other = g.add(
        "LoraLoaderModelOnly",
        model=g.last,
        lora_name="qwen-plain.safetensors",
        strength_model=1.0,
    )
    less = g.add("ModelMergeSubtract", model1=other, model2=g.last, multiplier=1.0)
    g.saved = g.add(
        "LoraSave",
        filename_prefix="splash-saved",
        rank=4,
        lora_type="standard",
        bias_diff=True,
        model_diff=less,
    )


@case("qwen h3-image", "TrainLoraNode, SaveLoRA")
def _(g):
    trained = g.add(
        "TrainLoraNode",
        model=g.last,
        latents=g.empty(seed=3),
        positive=g.yes,
        batch_size=1,
        grad_accumulation_steps=1,
        steps=2,
        learning_rate=0.0005,
        rank=4,
        optimizer="AdamW",
        loss_function="MSE",
        seed=0,
        training_dtype="fp32",
        lora_dtype="fp32",
        quantized_backward=False,
        algorithm="LoRA",
        gradient_checkpointing=False,
        checkpoint_depth=1,
        offloading=False,
        existing_lora="[None]",
        bucket_mode=False,
        bypass_mode=False,
    )
    g.saved = g.add("SaveLoRA", lora=trained, prefix="splash-saved")


@case("qwen z", "ScaleROPE")
def _(g):
    g.patch(
        "ScaleROPE",
        scale_x=0.8,
        shift_x=2.0,
        scale_y=1.2,
        shift_y=0.0,
        scale_t=1.0,
        shift_t=0.0,
    )


@case(ALL + " gguf", "SeamlessTiling")
def _(g):
    g.patch("SeamlessTiling", tile_x=True, tile_y=True)


@case(STORED, "SeamlessTiling with a LoRA and LoKr")
def _(g):
    g.lora("plain", 0.8)
    g.lora("lokr", 0.7)
    g.patch("SeamlessTiling", tile_x=True, tile_y=True)


@case("qwen h3", "ModelAttentionBackend")
def _(g):
    g.patch("ModelAttentionBackend", attention="pytorch attention")


@case("qwen h3", "BlockSparseAttention")
def _(g):
    g.patch(
        "BlockSparseAttention",
        **{"selection": "spark-attn", "selection.keep_percent": 20.0},
        start_percent=0.0,
        end_percent=1.0,
        dense_blocks="",
        min_tokens=0,
        extra_tokens=0,
        sink_conditioning="exact_kv_and_rows",
        verbose=False,
    )


@case("qwen", "ModelComputeDtype")
def _(g):
    g.patch("ModelComputeDtype", dtype="fp32")


@case("qwen", "QwenImage21Cache")
def _(g):
    g.patch("QwenImage21Cache", device="auto", dtype="default")


@case("qwen", "TorchCompileModel")
def _(g):
    g.patch("TorchCompileModel", backend="inductor")


# ControlNets.


def control(g, **more):
    channels, side, frames = {
        "qwen": (64, 16, False),
        "z": (16, 8, False),
        "h3": (24, 16, True),
    }[g.model]
    vae = g.add("SplashTestVAE", channels=channels, side=side, frames=frames)
    name = {"qwen": "qwen", "z": "z-image", "h3": "h3"}[g.model]
    patch = g.add("ModelPatchLoader", name=g.net or f"{name}.safetensors")
    if g.flawed:
        patch = g.add("SplashTestFlawed", model_patch=patch)
    width, height = (
        (128, 96) if g.model == "h3" else (g.shape[3] * side, g.shape[2] * side)
    )
    image = g.add(
        "SplashTestImage",
        width=width,
        height=height,
        frames=22 if g.model == "h3" else 1,
        seed=4,
    )
    if g.model == "h3":
        g.patch(
            "MiniMaxH3FunControlNetApply",
            model_patch=patch,
            vae=vae,
            strength=0.8,
            control_video=image,
            **({"start_percent": 0.0, "end_percent": 1.0} | more),
        )
    else:
        g.patch(
            "ZImageFunControlnet",
            model_patch=patch,
            vae=vae,
            strength=0.8,
            image=image,
            **more,
        )
    if g.model == "z":
        how = "ends the rows of a ControlNet with the step"
        g.patch("SplashTestPatch", how=how)
    return image


@case(FEW, "Fun ControlNet")
def _(g):
    control(g)


@case(
    "qwen z", "Fun ControlNet with a mask, for some of the steps, with CFG and a LoRA"
)
def _(g):
    g.cfg = 3.0
    g.lora("plain", 0.8)
    image = g.add("SplashTestImage", width=256, height=192, frames=1, seed=5)
    control(g, inpaint_image=image, mask=masked(g), start_percent=0.0, end_percent=0.3)


@case("qwen", "Fun ControlNet with a LoRA of norms and an input layer")
def _(g):
    g.lora("norms", 0.8)
    control(g)


@case(FEW, "two Fun ControlNets")
def _(g):
    control(g)
    control(g, start_percent=0.1)


@case("h3", "Fun ControlNet with a mask, a sound and a picture to go by, and a LoRA")
def _(g):
    g.lora("plain", 0.8)
    g.values(
        minimax_keyframes=[
            {
                "resolved_frame_index": 0,
                "latent": {"random": [1, 24, 1, 6, 8], "seed": 3},
                "audio_latent": {"random": [1, 32, 2, 5], "seed": 5},
            }
        ]
    )
    source = g.add("SplashTestImage", width=128, height=96, frames=22, seed=5)
    mask = g.add("SolidMask", value=1.0, width=64, height=48)
    control(g, mask=mask, source_video=source)


@case("qwen z", "Fun ControlNet, an odd size and a batch of 2")
def _(g):
    g.shape = [2, g.shape[1], *{"qwen": (13, 17), "z": (17, 23)}[g.model]]
    control(g)


@case("qwen", "Fun ControlNet with reference images")
def _(g):
    g.values(reference_latents=[{"random": [1, 64, 8, 6], "seed": 3}], image_slots=[3])
    control(g)


@case(
    "qwen",
    "Fun ControlNet with weight hooks (CreateHookLoraModelOnly)",
)
def _(g):
    hook = g.add(
        "CreateHookLoraModelOnly",
        lora_name="qwen-plain.safetensors",
        strength_model=0.8,
    )
    g.yes = g.add(
        "ConditioningSetProperties",
        cond_NEW=g.yes,
        hooks=hook,
        strength=1.0,
        set_cond_area="default",
    )
    g.cfg = 3.0
    control(g)


@case("z", "Fun ControlNet whose refiners add nothing (version 2.0)")
def _(g):
    g.flawed = True
    control(g)


@case(FEW, "Fun ControlNet beside a pack's patch between the blocks")
def _(g):
    how = {"z": "looks at every block"}.get(
        g.model, "replaces a block and scales what it makes"
    )
    g.patch("SplashTestPatch", how=how)
    control(g)


# What nodes of others do.


for how, models in {
    "replaces a block and scales what it makes": "qwen h3",
    "gives a block other places": "qwen h3",
    "gives all blocks other places": "qwen",
    "gives each block places of its own, and looks at the rows": "qwen",
    "turns the rows of a block as no places do": "qwen h3",
    "looks at every block": "qwen z",
    "changes the rows before the blocks": "qwen",
    "changes queries and keys": "qwen",
    "replaces the attention": "qwen z",
    "hooks a layer": "qwen z h3",
    "hooks a layer as a run begins": "qwen",
    "hooks a layer in the middle of a run": "qwen",
    "computes with code of its own in a block's place": "qwen",
    "computes with code of its own in all blocks": "qwen",
}.items():

    @case(models, f"a pack's patch that {how}")
    def _(g, how=how):
        g.patch("SplashTestPatch", how=how)


# Text encoders.

TEXTS = "qwen3-4b qwen3vl-8b"
LARGE = 20 << 30  # the memory that merging two whole text encoders takes in the test


@case(TEXTS, "CLIPTextEncode")
def _(g):
    pass


@case("qwen3-4b", "CLIPSetLastLayer")
def _(g):
    g.clip = g.add("CLIPSetLastLayer", clip=g.clip, stop_at_clip_layer=-3)


for kind in ("LoraLoader", "LoraLoaderBypass"):

    @case("qwen3-4b", f"{kind}, for the text encoder")
    def _(g, kind=kind):
        model = g.add(
            "UNETLoader", unet_name="qwen.safetensors", weight_dtype="default"
        )
        g.nodes["lora"] = node(
            kind,
            model=model,
            clip=g.clip,
            lora_name="text-plain.safetensors",
            strength_model=0.0,
            strength_clip=0.8,
        )
        g.clip = ["lora", 1]


@case("qwen3-4b", "CLIPAttentionMultiply")
def _(g):
    g.clip = g.add("CLIPAttentionMultiply", clip=g.clip, q=1.1, k=1.0, v=1.0, out=0.9)


@case("qwen3-4b" if server.memory() > LARGE else "", "CLIPMergeSimple")
def _(g):
    model = g.add("UNETLoader", unet_name="qwen.safetensors", weight_dtype="default")
    g.nodes["lora"] = node(
        "LoraLoader",
        model=model,
        clip=g.clip,
        lora_name="text-plain.safetensors",
        strength_model=0.0,
        strength_clip=1.0,
    )
    g.clip = g.add("CLIPMergeSimple", clip1=g.clip, clip2=["lora", 1], ratio=0.5)


@case("qwen3-4b", "TextGenerateV2 (a prompt writer)")
def _(g):
    text = g.add(
        "TextGenerateV2",
        clip=g.clip,
        prompt="a fox",
        max_length=2,
        sampling_mode="off",
        thinking=False,
        use_default_template=True,
        mtp="off",
    )
    g.made = g.add("CLIPTextEncode", clip=g.clip, text=text)


@case("qwen3-4b", "SetClipHooks with keyframes")
def _(g):
    late = g.add("CreateHookKeyframe", strength_mult=0.3, start_percent=0.5)
    hook = g.add(
        "CreateHookLora",
        lora_name="text-plain.safetensors",
        strength_model=0.0,
        strength_clip=0.8,
    )
    hook = g.add("SetHookKeyframes", hooks=hook, hook_kf=late)
    g.clip = g.add(
        "SetClipHooks", clip=g.clip, hooks=hook, apply_to_conds=True, schedule_clip=True
    )


@case("qwen3vl-8b", "TextEncodeQwenImage21 with a reference image")
def _(g):
    image = g.add("SplashTestImage", width=128, height=96, frames=1, seed=4)
    vae = g.add("SplashTestVAE", channels=64, side=16, frames=False)
    g.made = g.add(
        "TextEncodeQwenImage21",
        clip=g.clip,
        prompt="make it snow",
        negative_prompt="",
        vae=vae,
        resolution=128,
        **{"images.image_1": image},
    )


# VAEs, by the published file.


class Pixels(Graph):
    """A workflow from a picture to a latent and back."""

    FILES = {"qwen-vae": "qwen_image_2.1_vae_bf16.safetensors"}

    def __init__(self, model, splash):
        self.model, self.splash, self.nodes, self.saved = model, splash, {}, None
        self.vae = self.add(
            "SplashVAELoader" if splash else "VAELoader", vae_name=self.FILES[model]
        )
        self.image = self.add(
            "SplashTestImage", width=256, height=192, frames=1, seed=4
        )

    def finish(self):
        latent = self.add("VAEEncode", pixels=self.image, vae=self.vae)
        again = self.add(
            "VAEEncode",
            pixels=self.add("VAEDecode", samples=latent, vae=self.vae),
            vae=self.vae,
        )
        self.add("SplashTestSave", latent=again)
        return self.nodes


@case("qwen-vae", "VAEEncode, VAEDecode")
def _(g):
    pass


def loras(folder):
    """Small updates of every kind for the tiny models."""
    import torch
    from safetensors.torch import load_file, save_file

    random = torch.Generator().manual_seed(3)

    def normal(*shape):
        return 0.2 * torch.randn(shape, generator=random)

    def low(name, outputs, inputs, rank=4):
        return {
            f"{name}.lora_A.weight": normal(rank, inputs),
            f"{name}.lora_B.weight": normal(outputs, rank),
        }

    def save(name, tensors):
        return save_file(
            {k: t.clone() for k, t in tensors.items()}, folder / f"{name}.safetensors"
        )

    block = "transformer_blocks.1."
    save(
        "qwen-plain",
        low(f"transformer.{block}attn.to_q", 512, 512)
        | {f"transformer.{block}attn.to_q.alpha": torch.tensor(2.0)}
        | low(f"transformer.{block}img_mlp.out", 512, 1536)
        | low("transformer.img_in", 512, 64),
    )
    save(
        "qwen-parts",
        low(f"{block}img_mlp.gate_layer", 1536, 512)
        | low(f"{block}img_mlp.proj", 1536, 512),
    )
    kinds = {
        "lokr": {
            "lokr_w1": normal(8, 8),
            "lokr_w2_a": normal(64, 4),
            "lokr_w2_b": normal(4, 64),
            "alpha": torch.tensor(4.0),
        },
        "loha": {
            "hada_w1_a": normal(512, 4),
            "hada_w1_b": normal(4, 512),
            "hada_w2_a": normal(512, 4),
            "hada_w2_b": normal(4, 512),
        },
        "glora": {
            "a1.weight": normal(4, 512),
            "a2.weight": normal(512, 4),
            "b1.weight": normal(4, 512),
            "b2.weight": normal(512, 4),
        },
        "oft": {"oft_blocks": normal(8, 64, 64)},
        "boft": {"oft_blocks": normal(3, 64, 8, 8)},
        "dora": {
            "lora_A.weight": normal(4, 512),
            "lora_B.weight": normal(512, 4),
            "dora_scale": 1 + normal(512, 1).abs(),
        },
        "set": {"set_weight": normal(512, 512)},
    }
    for kind, tensors in kinds.items():
        names = [f"{block}attn.to_k", f"{block}attn.to_out.0"]
        save(
            f"qwen-{kind}",
            {
                f"diffusion_model.{module}.{name}": t
                for module in names
                for name, t in tensors.items()
            },
        )
    save(
        "qwen-norms",
        {
            f"{block}attn.norm_q.diff": normal(128),
            "txt_in.text_norm.diff": normal(4096),
            "img_in.diff": normal(512, 64),
        },
    )
    for name in ("plain", "parts", "lokr", "dora"):
        for model in STORED.split():
            save(f"{model}-{name}", load_file(folder / f"qwen-{name}.safetensors"))
    layer = "text_encoders.qwen3_4b.transformer.model.layers.3."
    save(
        "text-plain",
        low(f"{layer}self_attn.q_proj", 4096, 2560)
        | low(f"{layer}mlp.up_proj", 9728, 2560),
    )
    layer = "layers.1."
    save(
        "z-plain",
        low(f"{layer}attention.to_q", 3840, 3840)
        | low(f"{layer}attention.to_out.0", 3840, 3840)
        | low("cap_embedder.1", 3840, 2560),
    )
    save(
        "z-parts",
        low(f"{layer}attention.to_v", 3840, 3840)
        | low("noise_refiner.0.feed_forward.w1", 10240, 3840),
    )
    save(
        "z-lokr",
        {
            f"diffusion_model.{layer}feed_forward.w2.{n}": t
            for n, t in kinds["lokr"].items()
            if n != "alpha"
        }
        | {
            f"diffusion_model.{layer}feed_forward.w2.lokr_w1": normal(8, 16),
            f"diffusion_model.{layer}feed_forward.w2.lokr_w2_a": normal(480, 4),
            f"diffusion_model.{layer}feed_forward.w2.lokr_w2_b": normal(4, 640),
        },
    )
    save("ideogram-plain", low(f"diffusion_model.{layer}attention.qkv", 13824, 4608))
    save(
        "ideogram-parts",
        low(f"diffusion_model.{layer}feed_forward.w2", 4608, 12288)
        | low("diffusion_model.adaln_proj", 512, 4608),
    )
    for model in ("h3", "h3-image"):
        row = 96 * (1 if model == "h3" else 3)
        tensors = low("diffusion_model.blocks.1.attn.qkv_proj", 1536, 512) | low(
            "diffusion_model.final_layer.video_out", row, 512
        )
        save(f"{model}-plain", tensors)
        save(
            f"{model}-parts",
            low("diffusion_model.blocks.2.mlp.fc1", 3072, 512)
            | low("diffusion_model.token_refiner.blocks.0.mlp.fc2", 512, 1536),
        )
    save(
        "h3-lokr",
        {
            f"diffusion_model.blocks.1.attn.out_proj.{n}": t
            for n, t in kinds["lokr"].items()
        },
    )
    grown = {}
    for stream, width in (("video", 96), ("audio", 32)):
        name = f"diffusion_model.final_layer.{stream}_out"
        grown |= low(name, 3 * width, 512) | {
            f"{name}.reshape_weight": torch.tensor([3 * width, 512]),
            f"{name}.bias.set_weight": normal(3 * width),
        }
    save("h3-heads", grown)


WAYS = {
    "step": "the engine",
    "encode": "the engine",
    "blocks": "the engine, with hand-over",
    "": "ComfyUI",
}


def survey(folder, words=(), part="1/1"):
    """What became of each case: the model, its name, the way, why not another, the difference."""
    chosen = [
        c for c in CASES if not words or all(word in f"{c[0]} {c[1]}" for word in words)
    ]
    first, parts = map(int, part.split("/"))
    chosen = chosen[first - 1 :: parts]
    # The published files, for the cases that need one.
    files = {
        "qwen3vl-8b": ("QWEN3VL_8B", "text_encoders/" + Prompt.FILES["qwen3vl-8b"][0]),
        "qwen-vae": ("QWEN_VAE", "vae/" + Pixels.FILES["qwen-vae"]),
    }
    files = {model: (os.environ.get(name), to) for model, (name, to) in files.items()}
    chosen = [c for c in chosen if files.get(c[0], [True])[0]]
    with tempfile.TemporaryDirectory(prefix="splash-models-") as models:
        import tiny

        wanted = {{"qwen3-4b": "text"}.get(c[0], c[0]) for c in chosen}
        tiny.make(Path(models), wanted, numbers=bool(ENGINE))
        loras(Path(models) / "loras")
        for real, to in files.values():
            if real:
                (Path(models) / to).symlink_to(real)
        listening = {"SPLASH_ENGINE": str(server.HERE / "listening")}
        # Its default attention on a Mac masks a text otherwise than the model means.
        flags = ["--use-pytorch-cross-attention"] if ENGINE else []
        comfy = ComfyUI(folder, models, flags=flags, **(listening if ENGINE else {}))
        try:
            for model, name, change in chosen:
                yield model, name, *compared(comfy, model, change)
        finally:
            comfy.end()


def way_of(model, lines, log):
    """Which way a run went, a key of WAYS, and why if ComfyUI computed it."""
    way = (
        "blocks"
        if any(line.get("do") == "blocks" for line in lines)
        else "encode"
        if model in (*Prompt.FILES, *Pixels.FILES)
        else "step"
    )
    # Without what the user may do about it, and whose node it is.
    # Of a model: a ControlNet of its own is a hand-over.
    said = r"computes (?!the ControlNet of).* itself, more slowly: (.*?)(?:\. .*)?$"
    why = re.findall(said, log, re.MULTILINE)
    why = [reason.replace(" of splash-tests", "") for reason in why]
    if why or not any(line.get("do") == way for line in lines):
        way = ""
    return way, why[0] if why else ""


def compared(comfy, model, change):
    made = []

    def graph_of(splash, noise=7):
        kinds = (kind for kind in (Prompt, Pixels) if model in kind.FILES)
        graph = next(kinds, Graph)(model, splash)
        graph.noise = noise
        change(graph)
        return graph

    for splash in (False, True):
        graph = graph_of(splash)
        comfy.new_lines(), comfy.new_log()
        try:
            made.append(
                comfy.saved(graph.finish())
                if graph.saved
                else comfy.latents(graph.finish())
            )
        except RuntimeError as error:
            made.append(str(error))
    lines, log = comfy.new_lines(), comfy.new_log()
    if graph.saved and not isinstance(made[0], str) and not isinstance(made[1], str):
        assert made[0].keys() == made[1].keys(), (list(made[0])[:5], list(made[1])[:5])
        apart = max(
            float((a - b).abs().max()) for a, b in zip(*map(updates, made), strict=True)
        )
        return "ComfyUI", "it takes the weights themselves", apart, lines
    way, why = way_of(model, lines, log)
    native, ours = made
    if isinstance(ours, str):
        return (
            "fails in ComfyUI too" if isinstance(native, str) else "FAILS",
            ours.strip().splitlines()[-1][:300],
            None,
            lines,
        )
    if isinstance(native, str):
        return (
            WAYS[way],
            "where ComfyUI alone fails: " + native.strip().splitlines()[-1][:200],
            None,
            lines,
        )
    assert native.keys() == ours.keys()
    apart = max(distance(native[k], ours[k]) for k in native)
    other = graph_of(True, noise=8).finish()
    if way in ("step", "blocks") and other != graph.nodes:
        # Another seed goes the same way, though nothing is loaded anew for it.
        comfy.latents(other)
        again, reason = way_of(model, comfy.new_lines(), comfy.new_log())
        if again != way:
            return f"{WAYS[way]}, and the next run {WAYS[again]}", reason, apart, lines
    if way and any("replaced" in line and "do" not in line for line in lines):
        return f"{WAYS[way]}, with weights that ComfyUI computes", "", apart, lines
    return WAYS[way], why, apart, lines


def distance(wanted, made):
    """The largest difference by the largest value; what is no number must be so in both."""
    if not wanted.isfinite().equal(made.isfinite()):
        return float("inf")
    wanted, made = (t[t.isfinite()] for t in (wanted, made))
    if not wanted.numel():
        return 0.0
    return float((wanted - made).abs().max() / wanted.abs().max().clamp(min=1e-9))


def updates(tensors):
    """What a file's tensors come to: two matrices of a LoRA only do so together."""
    for name in sorted(tensors):
        if name.endswith("lora_up.weight"):
            yield (
                tensors[name].double()
                @ tensors[name.replace("lora_up", "lora_down")].double()
            )
        elif not name.endswith("lora_down.weight"):
            yield tensors[name].double()


NAMES = {
    "qwen": "Qwen-Image-2.1",
    "int8": "Qwen-Image-2.1 int8",
    "fp8": "Qwen-Image-2.1 fp8",
    "nvfp4": "Qwen-Image-2.1 fp4",
    "gguf": "Qwen-Image-2.1 GGUF",
    "z": "Z-Image",
    "ideogram": "Ideogram 4.6",
    "h3": "MiniMax-H3",
    "h3-image": "MiniMax-H3-Image",
    "qwen3-4b": "Qwen3 4B",
    "qwen3vl-8b": "Qwen3-VL 8B",
    "qwen-vae": "Qwen-Image-2.1's VAE",
}


def documented():
    """The way that docs/comfyui.md says each case goes, by the case and its model."""
    ways, models = {}, {name: model for model, name in NAMES.items()}
    for line in (server.ROOT / "docs/comfyui.md").read_text().splitlines():
        cells = [cell.strip() for cell in line.strip("| ").split(" | ")]
        if len(cells) == 3:
            for model in cells[1].replace(" (published)", "").split(", "):
                if model in models:
                    ways[cells[0], models[model]] = cells[2]
    return ways


def main(folder, *words):
    server.use(folder)
    ways = documented()
    table = "--table" in words
    part = next((w[7:] for w in words if w.startswith("--part=")), "1/1")
    words = [w for w in words if not w.startswith("--")]
    rows, bad = collections.OrderedDict(), 0
    for model, name, way, why, apart, lines in survey(folder, words, part):
        said = way if "fails" in way or not why else f"{way}: {why}"
        other = (
            "" if ways.get((name, model)) == said else ", not as docs/comfyui.md says"
        )
        far = FAR_IN_PIXELS if model in Pixels.FILES else FAR
        wrong = way == "FAILS" or (apart is not None and not apart < far) or other
        bad += bool(wrong)
        parts = sum(line.get("do") == "blocks" for line in lines)
        print(
            f"{'WRONG ' if wrong else ''}{model:9}{name}: {way}{f', {parts} runs of blocks' if parts else ''}"
            f"{f' ({why})' if why else ''}{'' if apart is None else f', {apart:.1e} apart'}{other}",
            flush=True,
        )
        rows.setdefault((name, said), []).append(model)
    cases = {(name, model) for model, name, _ in CASES}
    for name, model in () if words else ways.keys() - cases:
        print(f"WRONG {model:9}{name}: in docs/comfyui.md, and no case")
        bad += 1
    if table:
        print("\n| node or use | models | way |\n|---|---|---|")
        for (name, said), models in rows.items():
            print(f"| {name} | {', '.join(NAMES[m] for m in models)} | {said} |")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(*sys.argv[1:])
