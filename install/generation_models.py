"""The models `splash generate` runs: what each is made of, what it makes, and how.

Each is a fixed set of published files: a denoiser with its text encoder, its
decoders and, for a video, the adapters that make it run in few steps, each in so
many. How a model denoises goes with its very files, so each repository is named at a
commit. DiffusionModel.files has them by the paths that they get in its installation:

  text_encoder/, denoiser/, pixels/, preview/
                         a model.safetensors each, which the engine reads
                         (Generator.hpp); only MiniMax's have a preview/
  audio/, fast_pixels/   the same of a video model: its sound's decoder, and
                         the pixels/ of --fast-decoder
  adapter_STEPS/         its adapter for so many steps, of a model that has one
  distillation/          and what that takes off the denoiser (DISTILLATION); both
                         may come later (DiffusionModel.with_steps)
  tokenizer/             the release's tokenizer.json, and of MiniMax's the
                         tokenizer_config.json that names the tokens it adds
  rewriting/             what MiniMax publishes for a chat model to write a
                         prompt out with (server/rewriting.py); Ideogram's is a
                         part of Splash

diffusion.py installs them, and server/generate.py has the engine run them. Nothing
here looks at the disk or asks the Hub. dev/tools/write_generation_models.py writes the
table that the app reads out of it, once anything here has changed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from server import references

from . import models


@dataclass(frozen=True)
class Source:
    """A Hub repository at a commit."""

    repo: str
    revision: str


@dataclass(frozen=True)
class SpeedAdapter:
    """An adapter a model was distilled into, to denoise in few steps."""

    source: Source
    file: str
    # The noise level each step starts from, 1 all noise, before the shifts of
    # the picture's and the sound's levels towards noise (server/denoising.py).
    levels: tuple[float, ...]
    video_shift: float = 1.0
    audio_shift: float = 1.0
    # Whether a step goes on with new noise, or along the predicted velocity.
    renoise: bool = False
    # The LoRA that made the denoiser of the model that this adapter was made for,
    # and is taken off it: smaller than another denoiser.
    distillation: tuple[Source, str] | None = None
    # Whose it is and its name, as its download says, of one that comes later
    # (DiffusionModel.with_steps), which has the model's license.
    title: str = ""

    @property
    def steps(self):
        return len(self.levels)

    @property
    def path(self):
        """Its assembly path, whose first part is its role in the record."""
        return f"adapter_{self.steps}/model.safetensors"

    @property
    def files(self):
        """What its steps need, as DiffusionModel.files has it."""
        files = {self.path: (self.source, self.file)}
        if self.distillation:
            files[DISTILLATION] = self.distillation
        return files

    @property
    def loras(self):
        """The LoRAs that its steps run with, by their assembly paths, and at which
        strengths."""
        off = [(DISTILLATION, -1.0)] if self.distillation else []
        return [*off, (self.path, 1.0)]


@dataclass(frozen=True)
class Schedule:
    """Noise levels that go by the size of a picture: a larger one stays longer
    at high ones (server/denoising.py scheduled_steps)."""

    steps: int
    # The log odds of the levels are normal, with this mean for 512 x 512 pixels
    # and this deviation.
    mean: float
    deviation: float
    # What e times as many pixels add to the mean.
    growth: float


@dataclass(frozen=True)
class Family:
    """What the models of one maker have in common."""

    # As an installation's record names it.
    name: str
    # What an installation says of its models' licenses before a download, ahead
    # of where the model's is.
    notice: str
    # Whether that keeps anyone from a use.
    limits_use: bool = True
    # Whether Hugging Face gives the files only to those who accepted the license
    # on the model's page.
    gated: bool = False
    # Reads the pictures one of its picture models edits (server/references.py);
    # None of a family whose models edit none.
    pictures: Callable[[list], Iterator[references.Reference]] | None = None
    # The text the text encoder reads around a prompt and its pictures: a turn
    # ahead of theirs, whose states the denoiser does not get, and what opens
    # and closes theirs.
    system: str = ""
    before: str = ""
    after: str = ""
    # What closes a prompt with pictures, if something else.
    after_edit: str | None = None
    # The most tokens the text encoder reads.
    max_tokens: int | None = None
    # Whether an edit is as large as its first picture and takes from it the
    # pixels that it did not change (runtime/diffusion/Snapback.hpp).
    snaps_back: bool = False
    # Whether --rewrite writes its prompts by Ideogram's requests, as captions in
    # JSON.
    captions: bool = False


@dataclass(frozen=True)
class DiffusionModel:
    # Its ID, as --model takes it.
    name: str
    # What it is called where there is no room for that, as in the app, in either
    # weights.
    title: str
    family: Family
    # Assembly path -> the repository and its file.
    files: dict[str, tuple[Source, str]]
    # The size it makes unless asked for another, and the most pixels its
    # release makes.
    size: tuple[int, int]
    max_pixels: int
    license: str
    # The least and the greatest side its release makes, and how many times the
    # other one may be at most, if it says.
    sides: tuple[int, int] = (references.SIDE, references.MAX_SIDE)
    max_aspect: int | None = None
    # The noise level each step starts from, of a denoiser that was itself
    # distilled; empty of one whose file states them, of one that takes an
    # adapter, and of one whose levels go by the size.
    levels: tuple[float, ...] = ()
    schedule: Schedule | None = None
    # Each for another number of steps.
    adapters: tuple[SpeedAdapter, ...] = ()
    # Whether it takes references (server/references.py): a picture model may
    # have pictures to edit, and a video model made for them needs one.
    references: bool = False
    # Whether its projections are int8, or in 16 bits (_in_16_bits).
    quantized: bool = True

    @property
    def video(self):
        """Whether it makes videos, which have sound, or else pictures."""
        return "audio/model.safetensors" in self.files

    @property
    def steps(self):
        """The numbers of steps one may ask for, the first of which is the
        default; none of a model whose denoiser's file states its steps."""
        own = (len(self.levels),) if self.levels else ()
        if self.schedule:
            own = (self.schedule.steps,)
        return (*own, *(adapter.steps for adapter in self.adapters))

    def makes(self, size):
        """Whether its release makes pictures or videos of this size."""
        least, greatest = self.sides
        return (
            math.prod(size) <= self.max_pixels
            and least <= min(size) <= max(size) <= greatest
            and max(size) <= (self.max_aspect or math.inf) * min(size)
        )

    def size_in_shape(self, shape, area):
        """The size nearest to this shape, and in it to `area` pixels, that its
        release makes."""
        least, greatest = self.sides
        aspect = max(shape) / min(shape)
        aspect = min(aspect, self.max_aspect or aspect, greatest / least)
        area = max(least**2 * aspect, min(area, greatest**2 / aspect))
        size = references.size_in_shape((aspect, 1), area)
        while not self.makes(size):  # by what a side was rounded up
            size = size[0] - references.SIDE, size[1]
        return size if shape[0] >= shape[1] else size[::-1]

    def adapter(self, steps):
        """The one for so many steps, or None."""
        return next((a for a in self.adapters if a.steps == steps), None)

    def with_steps(self, *numbers):
        """The model with the files that these numbers of steps need. Those of an
        adapter that `files` leaves out are downloaded once its steps are asked
        for (prepare), and are the installation's from then on."""
        files = dict(self.files)
        for adapter in self.adapters:
            if adapter.steps in numbers:
                files |= adapter.files
        return replace(self, files=files)

    @property
    def rewrites(self):
        """Whether there is what --rewrite needs."""
        return self.family.captions or any(
            path.startswith("rewriting/") for path in self.files
        )

    @property
    def previews(self):
        """Whether it comes with a decoder for --preview."""
        return "preview/model.safetensors" in self.files

    @property
    def sources(self):
        """What its files come from, by the role its record names it by:
        "target", the repository its ID names, and each component taken from
        another."""
        repo_id = models.split_model_id(self.name)[0]
        return {
            "target" if source.repo == repo_id else path.split("/")[0]: source
            for path, (source, _) in self.files.items()
        }


MINIMAX_H3 = Family(
    "MiniMax-H3",
    notice="In the European Union, the United Kingdom, South Korea and the United "
    "States it takes a separate license from MiniMax",
    pictures=references.for_minimax_picture,
)
QWEN_IMAGE = Family(
    "Qwen-Image-2.1",
    notice="It is licensed for research and evaluation alone, and commercial use "
    "takes a separate license from Qwen",
    pictures=references.for_qwen_picture,
    system="<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n",
    before="<|im_start|>user\n",
    after="<|im_end|>\n<|im_start|>assistant\n",
)
Z_IMAGE = Family(
    "Z-Image",
    notice="Its license, Apache 2.0, allows commercial use",
    limits_use=False,
    before="<|im_start|>user\n",
    after="<|im_end|>\n<|im_start|>assistant\n",
)
IDEOGRAM = Family(
    "Ideogram-4.6",
    notice="It is licensed for non-commercial use, and for commercial use by those "
    "with a revenue below US$1 million a year, but not for a commercial service that "
    "gives others the model",
    pictures=references.for_ideogram_picture,
    before="<|im_start|>user\n",
    after="<|im_end|>\n<|im_start|>assistant\n",
    after_edit="<|im_end|>\n",
    max_tokens=2048,
    snaps_back=True,
    captions=True,
    gated=True,
)

VIDEO = Source("Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a")
PICTURE = Source(
    "Comfy-Org/MiniMax-H3-Image", "bacff39403ac8e4a4cb6e34d5a130455b3da3bf2"
)
RELEASE = Source("MiniMaxAI/MiniMax-H3", "12253298adb81e36757eabebb81d2ba1c0cc70cc")
EXPANDER = Source(
    "MiniMaxAI/MiniMax-H3-Image-PE", "35603d4b63949afa12cb098227fffefedf081afa"
)
TURBO = Source("lightx2v/Minimax-h3-Turbo", "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e")
# Others' adapters, converted to the pruned denoiser.
CONVERTED = Source("Kijai/MiniMax-H3_comfy", "01187b7590c2b2d9a4317ad35570604b7f3e8267")
# Tiny decoders of the models' latents, for previews (Preview.hpp).
PREVIEW = Source("Kijai/MiniMax-H3-TAE", "bcec7bc2b0e0a277bd0d5c028605590de711bfb6")
QWEN = Source("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b")
LIGHTNING = Source(
    "lightx2v/Qwen-Image-2.1-Lightning-v2-RL",
    "682b2529ffb5ae9ba39ceb81a31ce99e602da2ee",
)
QWEN_RELEASE = Source(
    "Qwen/Qwen-Image-2.1-Turbo", "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
)
Z_IMAGE_TURBO = Source(
    "Comfy-Org/Z-Image-Turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5"
)
Z_IMAGE_RELEASE = Source(
    "Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6"
)
IDEOGRAM_RELEASE = Source(
    "ideogram-ai/Ideogram-4.6-dev-Comfy", "d93b2476272e07ca999f8931ed950b7d8691c2ac"
)

PIKA_FLEX = SpeedAdapter(
    VIDEO,
    "loras/pika_h3_flex_fl2va_v1_bf16.safetensors",
    levels=(1.0, 0.75, 0.5, 0.25, 0.1, 0.04),
    video_shift=12.0,
    audio_shift=3.0,
    renoise=True,
)
PIKA_FLEX_REFERENCES = replace(
    PIKA_FLEX, file="loras/pika_h3_flex_ref2va_v1_bf16.safetensors"
)
TURBO_4 = SpeedAdapter(
    TURBO,
    "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
    levels=(1.0, 0.75, 0.5, 0.25),
    video_shift=6.0,
    audio_shift=3.0,
)
TURBO_8 = SpeedAdapter(
    CONVERTED,
    "loras/minimax_h3_fl2v_turbo_8step_v1.2_768p_pruned_avg_rank_24_bf16.safetensors",
    levels=(1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125),
    video_shift=12.0,
    audio_shift=3.0,
)
# pi-H3 1.5 of Lakonik/pi-H3. Its policy holds the clean latent a step predicts,
# which is to go along the velocity; its last step is half as long as the others.
PI_2 = SpeedAdapter(
    CONVERTED,
    "loras/pi-H3/minimax_pi_h3_1_5_2step_fl2va_pruned_rank_64_fp16.safetensors",
    levels=(1.0, 1 / 3),
    video_shift=12.0,
    audio_shift=3.0,
)

LIGHTNING_4 = SpeedAdapter(
    LIGHTNING,
    "qwen_image_21_lightning_v2_rl_4steps_lora_rank64.safetensors",
    levels=(1.0, 0.95418, 0.89508, 0.704534),
    distillation=(
        QWEN,
        "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
    ),
    title="LightX2V's Lightning v2 RL",
)

# The assembly path of SpeedAdapter.distillation.
DISTILLATION = "distillation/model.safetensors"

# What reads the prompt of every model of MiniMax's, from the same repositories
# for each, so that the Hub cache holds it once.
TEXT_FILES = {
    "text_encoder/model.safetensors": (
        VIDEO,
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    ),
    "tokenizer/tokenizer.json": (RELEASE, "tokenizer/tokenizer.json"),
    "tokenizer/tokenizer_config.json": (RELEASE, "tokenizer/tokenizer_config.json"),
}

# The autoencoder of a video's pixels with NVIDIA's Sol-H3-VAE for its decoder.
FAST_PIXELS = "fast_pixels/model.safetensors"

# What a chat model writes a video's prompt by, and what one from references by
# beside it.
GUIDE = {"rewriting/guide.md": (RELEASE, "docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md")}
REFERENCES_GUIDE = {
    "rewriting/references.md": (RELEASE, "docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md")
}


def _video_model(name, title, *adapters, references=False):
    task = "ref2va" if references else "fl2va"
    return DiffusionModel(
        name,
        title,
        MINIMAX_H3,
        files={
            "denoiser/model.safetensors": (
                VIDEO,
                f"diffusion_models/minimax_h3_{task}_pruned_int8_convrot.safetensors",
            ),
            "pixels/model.safetensors": (
                VIDEO,
                "vae/minimax_h3_video_vae_int8_convrot.safetensors",
            ),
            "audio/model.safetensors": (
                VIDEO,
                "vae/minimax_h3_audio_vae_fp32.safetensors",
            ),
            "preview/model.safetensors": (PREVIEW, "vae_approx/taeh3.safetensors"),
            FAST_PIXELS: (VIDEO, "vae/minimax_h3_sol_vae_int8_convrot.safetensors"),
            **{a.path: (a.source, a.file) for a in adapters},
            **GUIDE,
            **(REFERENCES_GUIDE if references else {}),
            **TEXT_FILES,
        },
        size=(832, 480),
        max_pixels=1344 * 768,
        license="https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
        adapters=adapters,
        references=references,
    )


def _in_16_bits(model):
    """The model in the weights published beside its int8 ones, which are BF16
    where those are int8, and F16 in an autoencoder."""

    def in_16_bits(source, file):
        kind = "fp16" if "vae/" in file else "bf16"
        return source, file.replace("int8_convrot", kind)

    repo_id, variant = models.split_model_id(model.name)
    return replace(
        model,
        name=f"{repo_id}:{variant}-BF16" if variant else f"{repo_id}:BF16",
        files={path: in_16_bits(*file) for path, file in model.files.items()},
        quantized=False,
    )


_IN_INT8 = (
    _video_model(
        "Comfy-Org/MiniMax-H3", "MiniMax-H3", PIKA_FLEX, TURBO_8, TURBO_4, PI_2
    ),
    _video_model(
        "Comfy-Org/MiniMax-H3:Ref2VA",
        "MiniMax-H3 from pictures",
        PIKA_FLEX_REFERENCES,
        references=True,
    ),
    DiffusionModel(
        "Comfy-Org/MiniMax-H3-Image",
        "MiniMax-H3-Image",
        MINIMAX_H3,
        files={
            "denoiser/model.safetensors": (
                PICTURE,
                "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
            ),
            "pixels/model.safetensors": (
                PICTURE,
                "vae/minimax_h3_image_vae_fp16.safetensors",
            ),
            **{
                f"rewriting/{name}": (EXPANDER, f"prompt/t2i/{name}")
                for name in (
                    "system_prompt.txt",
                    "task_prompt.txt",
                    "request_params.json",
                )
            },
            "rewriting/edit_prompt.txt": (EXPANDER, "prompt/edit/task_prompt.txt"),
            "preview/model.safetensors": (
                PREVIEW,
                "vae_approx/taeh3_image.safetensors",
            ),
            **TEXT_FILES,
        },
        size=(2048, 2048),
        max_pixels=20_000_000,
        license="https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE",
        references=True,
    ),
    DiffusionModel(
        "Comfy-Org/Qwen-Image-2.1:Turbo",
        "Qwen-Image-2.1",
        QWEN_IMAGE,
        files={
            "text_encoder/model.safetensors": (
                QWEN,
                "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            ),
            "denoiser/model.safetensors": (
                QWEN,
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            ),
            "pixels/model.safetensors": (
                QWEN,
                "vae/qwen_image_2.1_vae_bf16.safetensors",
            ),
            "tokenizer/tokenizer.json": (QWEN_RELEASE, "processor/tokenizer.json"),
        },
        size=(2048, 2048),
        # The largest of the sizes its release lists.
        max_pixels=2400 * 1792,
        license="https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/blob/main/LICENSE",
        levels=(
            1.0,
            0.978453,
            0.95418,
            0.926626,
            0.89508,
            0.845148,
            0.704534,
            0.414568,
        ),
        # Downloaded with its first use.
        adapters=(LIGHTNING_4,),
        references=True,
    ),
    DiffusionModel(
        "Comfy-Org/Z-Image-Turbo",
        "Z-Image-Turbo",
        Z_IMAGE,
        files={
            "text_encoder/model.safetensors": (
                Z_IMAGE_TURBO,
                "split_files/text_encoders/qwen_3_4b.safetensors",
            ),
            "denoiser/model.safetensors": (
                Z_IMAGE_TURBO,
                "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
            ),
            "pixels/model.safetensors": (
                Z_IMAGE_TURBO,
                "split_files/vae/ae.safetensors",
            ),
            "tokenizer/tokenizer.json": (Z_IMAGE_RELEASE, "tokenizer/tokenizer.json"),
        },
        size=(1024, 1024),
        max_pixels=2048 * 2048,
        license="https://github.com/Tongyi-MAI/Z-Image/blob/main/LICENSE",
        # Eight even steps, shifted towards noise by 3.
        levels=(1.0, 21 / 22, 0.9, 5 / 6, 0.75, 9 / 14, 0.5, 0.3),
    ),
    DiffusionModel(
        "ideogram-ai/Ideogram-4.6-dev-Comfy",
        "Ideogram-4.6",
        IDEOGRAM,
        files={
            # Of a gated repository, and so the first to download: one that may not
            # be read stops the installation before the others.
            "denoiser/model.safetensors": (
                IDEOGRAM_RELEASE,
                "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
            ),
            "pixels/model.safetensors": (
                IDEOGRAM_RELEASE,
                "vae/flux2-vae.safetensors",
            ),
            # The very files of Qwen-Image-2.1, so that the Hub cache holds them
            # once.
            "text_encoder/model.safetensors": (
                QWEN,
                "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            ),
            "tokenizer/tokenizer.json": (QWEN_RELEASE, "processor/tokenizer.json"),
        },
        size=(2048, 2048),
        max_pixels=references.IDEOGRAM_PIXELS,
        license="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/blob/main/"
        "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
        sides=references.IDEOGRAM_SIDES,
        max_aspect=references.IDEOGRAM_ASPECT,
        schedule=Schedule(steps=12, mean=1.25, deviation=2.25, growth=0.25),
        references=True,
    ),
)
# Of two that make the same, the first is the one that runs unless one is named.
MODELS = _IN_INT8 + tuple(map(_in_16_bits, _IN_INT8))


def named(model_id):
    """The model of this ID, in any case as the Hub takes one, or None."""
    return next((m for m in MODELS if m.name.lower() == model_id.lower()), None)
