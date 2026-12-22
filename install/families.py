"""The model families Splash serves, the DFlash2 draft released for each and
the chat format the server reads and writes each one's output in.

A target's family is the one the engine finds its configuration to describe,
by the rules it holds every start to (upstream.check_model), never its
repository's name.

Run as a script, it reports what each family makes of the options of
`splash serve`, which the desktop app reads as it launches to offer only the
models of these families, each only the options it can use (option_report):

    python install/families.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # Run as a script, from the installation's install/ folder: import its
    # siblings as the install package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "install"

from server import serve_options
from server.chat_format import FLINT, INKLING2, MUSE_GLIMMER, QWEN, ChatFormat
from server.images import INKLING_IMAGES, MUSE_IMAGES, QWEN_IMAGES, ImageFormat
from server.videos import MUSE_VIDEO, VideoFormat

from . import gguf, models


@dataclass(frozen=True)
class SamplingDefaults:
    """The sampling a family's publisher recommends for its models, which a
    request gets for each of these fields it leaves out."""

    temperature: float
    top_p: float
    top_k: int


# What Qwen publishes with every model of its families here but
# Qwen3.5-122B-A10B (generation_config.json): temperature 1.0, top_p 0.95,
# top_k 20. Each family's values hold with thinking or without, as vLLM's
# and SGLang's do (docs/api.md, Sampling).
QWEN_SAMPLING = SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20)
# What Qwen3.5-122B-A10B's generation_config.json gives, and Ornith-1.5-122B's
# the same: Qwen's with temperature 0.6.
QWEN3_5_122B_SAMPLING = SamplingDefaults(temperature=0.6, top_p=0.95, top_k=20)
# What Flint's GGUF release states (general.sampling.temp, top_p, top_k),
# which are Qwen's numbers.
FLINT_SAMPLING = SamplingDefaults(temperature=1.0, top_p=0.95, top_k=20)
# What Inkling 2's GGUF release states (general.sampling.temp, top_p, top_k):
# temperature 1.0 over every token.
INKLING2_SAMPLING = SamplingDefaults(temperature=1.0, top_p=1.0, top_k=0)
# What Muse Glimmer's release publishes (generation_config.json), and its GGUF
# release states (general.sampling.temp, top_p, top_k).
MUSE_GLIMMER_SAMPLING = SamplingDefaults(temperature=1.0, top_p=0.95, top_k=64)


@dataclass(frozen=True)
class TokenizerRelease:
    """A release whose transformers tokenizer, whole in its tokenizer-compat/,
    serves the checkpoints made of it that keep only its tiktoken tokenizer
    (tiktoken.model and its remote code, which Splash does not run): one
    whose tiktoken tokenizer files are the release's, byte for byte
    (upstream.borrowed_tokenizer)."""

    # The release's repository, and the commit whose tokenizer-compat/ files
    # an installation links.
    repo: str
    revision: str
    # The files of the release's tiktoken tokenizer at that commit, each with
    # its SHA-256: the vocabulary, the configuration that adds its tokens and
    # splits text before it, and the remote code that tokenizes and renders
    # a chat with them. A checkpoint that holds the same bytes has the
    # release's tokenizer, whose transformers form tokenizer-compat/ is; one
    # that changes any of them may not.
    files: tuple[tuple[str, str], ...]

    def identity(self):
        """The source an assembly's record names it by."""
        return {"repo": self.repo, "revision": self.revision}


# Qwen4-35B-A3B's release, whose tokenizer-compat/ its MLX conversions may
# leave out (dsif2012/Qwen4-35B-A3B-Uncensored-oQ4e-mtp and
# mlx-community/Qwen4-35B-A3B-oQ4e-mtp, whose four files are these, read
# 12-10). Its tokenizer files have not changed since 419177ea (12-03).
QWEN4_TOKENIZER = TokenizerRelease(
    "Qwen/Qwen4-35B-A3B",
    "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    (
        (
            "tiktoken.model",
            "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
        ),
        (
            "tokenizer_config.json",
            "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
        ),
        (
            "tokenization_qwen4.py",
            "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
        ),
        (
            "encoding_qwen4.py",
            "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
        ),
    ),
)


@dataclass(frozen=True)
class ModelFamily:
    # The family's name, as the engine names it (each target layout's family,
    # runtime/model/Qwen3_8.hpp, Qwen3_6Moe.hpp, Qwen4Exp.hpp, Flint.hpp,
    # Inkling2Loop.hpp and MuseGlimmer.hpp).
    name: str
    # The repository of the DFlash2 draft released for the family, as its
    # release publishes it (config.json and BF16 safetensors). Installations
    # follow its default branch as they follow the target's; None for an
    # audio model, which has no draft.
    draft_repo: str | None
    # How the family's model reasons and calls tools, and the tokens it
    # shares with the engine (server/chat_format.py); None for an audio
    # model, which serves transcription rather than chat.
    chat_format: ChatFormat | None
    # The sampling a request gets unless it names its own.
    sampling: SamplingDefaults
    # Whether the family's models have a vision tower, which an installation
    # loads from the target repository unless --language-only. The models of
    # a family without one serve text only, whatever their repository holds.
    vision: bool = True
    # How its tower takes images (server/images.py), and the weight types of
    # the GGUF vision projectors (mmproj) an installation loads for it, in
    # the order it prefers them when a repository holds several
    # (upstream.select_vision). Qwen's tower loads only exact ones, which
    # preparation copies or converts without rounding; Inkling's also Q8_0,
    # last, whose projections preparation keeps in Q8_0; Muse Glimmer's Q8_0
    # and then Q4_1, kept so too.
    image_format: ImageFormat = QWEN_IMAGES
    projectors: tuple[str, ...] = ("BF16", "F32", "F16")
    # The clip projector type of its tower's projectors (gguf.projector_type):
    # a projector of another type it does not load, whatever its weight
    # types (a muse-glimmer one beside a muse-glimmer-1.5 one).
    projector_type: str = gguf.QWEN_PROJECTOR
    # How its tower takes a video (server/videos.py), which its chat format
    # widens (ChatFormat.video_pad); None for a family whose models take no
    # video, whose video parts are refused.
    video_format: VideoFormat | None = None
    # Whether a source whose tower the installer refuses serves text, with
    # the refusal noted, rather than being refused: Inkling 2's, many of whose
    # conversions hold no tower, and which 1.7.2 served as text only. Another
    # family's such source asks for --language-only.
    text_fallback: bool = False
    # Whether its models run a looped adapter's passes (--loop-adapter).
    loops: bool = False
    # The drafts the family named before draft_repo, newest first. Where its
    # draft can come only from the Hub cache and the cache lacks it or holds
    # it in part, the first of them the cache holds whole stands in
    # (upstream.family_draft), and a --draft-revision commit may be one of
    # theirs (upstream._draft_names); a start that asks the Hub for the
    # draft moves an installation of one to draft_repo, as from any other
    # draft.
    former_drafts: tuple[str, ...] = ()
    # The release whose tokenizer serves an MLX target that keeps only its
    # tiktoken tokenizer (TokenizerRelease); None where a target must hold a
    # tokenizer.json.
    tokenizer_release: TokenizerRelease | None = None
    # Whether its models transcribe audio rather than serve chat completions:
    # they are installed from an MLX safetensors checkpoint with a processor
    # config and loaded by the engine's audio path (server/transcribe.py).
    audio: bool = False


FAMILIES = (
    ModelFamily("Qwen3.8-27B", "incoai/Qwen3.8-27B-DFlash2", QWEN, QWEN_SAMPLING),
    ModelFamily(
        "Qwen3.6-35B-A3B", "incoai/Qwen3.6-35B-A3B-DFlash2", QWEN, QWEN_SAMPLING
    ),
    # Its fine-tune Ornith-1.5-122B is the family too, and the draft
    # released for it the family's.
    ModelFamily(
        "Qwen3.5-122B-A10B",
        "incoai/Ornith-1.5-122B-DFlash2",
        QWEN,
        QWEN3_5_122B_SAMPLING,
    ),
    ModelFamily(
        "Qwen3.8-Flash-Next",
        "incoai/Qwen3.8-Flash-Next-DFlash2",
        QWEN,
        QWEN_SAMPLING,
    ),
    # Flash-Next's architecture at Qwen3.6-35B-A3B's sizes. Its DFlash2
    # draft, incoai's fine-tune of RadixArk's, keeps RadixArk's layout:
    # attention causal over 16 query heads. RadixArk's was its draft until
    # 1.8.0.
    ModelFamily(
        "Qwen4-35B-A3B",
        "incoai/Qwen4-35B-A3B-DFlash2",
        QWEN,
        QWEN_SAMPLING,
        loops=True,
        former_drafts=("RadixArk/Qwen4-35B-A3B-Dflash2",),
        tokenizer_release=QWEN4_TOKENIZER,
    ),
    # It has no vision tower.
    ModelFamily("Flint", "incoai/Flint-DFlash2", FLINT, FLINT_SAMPLING, vision=False),
    # Its vision tower is its release's and its MLX conversions' own, and an
    # inkling2v projector beside its GGUFs: Unsloth publishes it in BF16, F16
    # and F32, ggml-org in BF16 and Q8_0.
    ModelFamily(
        "Inkling-2-Mini",
        "incoai/Inkling-2-Mini-DFlash2",
        INKLING2,
        INKLING2_SAMPLING,
        image_format=INKLING_IMAGES,
        projectors=("BF16", "F32", "F16", "Q8_0"),
        projector_type=gguf.INKLING_PROJECTOR,
        text_fallback=True,
    ),
    # Its vision tower is a muse-glimmer-1.5 projector beside its GGUFs: its
    # publisher's holds the blocks' matrices in Q4_1 and Q8_0 (and so does
    # Unsloth's, though named Q4_K_M), and other publishers' are BF16, F16 or
    # Q8_0. Some publishers ship only a muse-glimmer projector, of one summed
    # patch embedding, the converter's form for 1.0's and 1.5's towers alike
    # (see gguf.MUSE_GLIMMER_PROJECTOR). Checkpoints can carry a BF16 or
    # Meta INT4 tower. Unsupported towers fall back to text as Inkling 2's do.
    ModelFamily(
        "Muse-Glimmer-1.5-30B",
        "meta-models/Muse-Glimmer-1.5-30B-assistant",
        MUSE_GLIMMER,
        MUSE_GLIMMER_SAMPLING,
        image_format=MUSE_IMAGES,
        projectors=("BF16", "F32", "F16", "Q8_0", "Q4_1"),
        projector_type=gguf.MUSE_GLIMMER_PROJECTOR,
        text_fallback=True,
        video_format=MUSE_VIDEO,
    ),
)

# Families served by the transcription API rather than chat: no DFlash2 draft,
# no vision tower, and loaded by the engine's audio path
# (server/transcribe.py). They are named beside the chat families by named()
# and are not offered as chat options to the app (option_report).
AUDIO_FAMILIES = (
    # Cohere Transcribe 2 (the 2B FastConformer encoder-decoder and its Nano
    # sibling).
    ModelFamily(
        "Cohere-Transcribe-2.0",
        None,
        None,
        SamplingDefaults(temperature=0.0, top_p=1.0, top_k=0),
        vision=False,
        audio=True,
    ),
)


def named(name):
    """The family called name, or None."""
    return next(
        (family for family in (*FAMILIES, *AUDIO_FAMILIES) if family.name == name),
        None,
    )


# The fact a model's family must have for an option of the launcher's own,
# beside the shared ones (serve_options.SERVE_OPTIONS), to act on it, as
# ServeOption.needs names one: --language-only leaves out a vision tower.
LAUNCHER_NEEDS = {"--language-only": "vision"}
# The options of `splash serve` a transcription model (audio family) can use;
# the app's Server screen offers only these for its audio models (the rest
# configure chat, drafting, caching or the chat web page).
AUDIO_SERVE_OPTIONS = frozenset(
    {
        "--host",
        "--allowed-host",
        "--allowed-origin",
        "--api-key",
        "--served-model-name",
        "--max-request-size",
    }
)


def option_report(engine_facts):
    """What each family, by name, makes of the options of `splash serve`,
    from its facts: engine_facts, each family's facts of its layout by name,
    as the engine's families command gives them, and its own vision tower
    and what a request's effort does to its reasoning (whether it reaches
    the model, and whether it turns the reasoning on and off). Each family's
    report holds the flags of the options that need a fact it lacks
    (ServeOption.needs, LAUNCHER_NEEDS), which act on none of its models,
    the drafts the family named before its own (ModelFamily.former_drafts),
    the context its models serve: their native window, and the most past
    it, with YaRN; its models' default --activations; the --kv-format
    values they take; and the sampling a request of them gets where it names
    none."""
    needs = {
        option.flag: option.needs
        for option in serve_options.SERVE_OPTIONS
        if option.needs is not None
    } | LAUNCHER_NEEDS
    report = {}
    for family in (*FAMILIES, *AUDIO_FAMILIES):
        engine = engine_facts[family.name]
        chat = family.chat_format
        facts = engine | {
            "vision": family.vision,
            "reasoning_switch": bool(chat and chat.reasoning_switch),
            "prompt_switches_reasoning": bool(chat and chat.prompt_switches_reasoning),
            "loops": family.loops,
            "thinking_budget": bool(chat and chat.takes_thinking_budget),
        }
        unusable = {flag for flag, fact in needs.items() if not facts[fact]}
        if family.audio:
            unusable |= {
                option.flag
                for option in serve_options.SERVE_OPTIONS
                if option.flag not in AUDIO_SERVE_OPTIONS
            }
        report[family.name] = {
            "audio": family.audio,
            "unusable": sorted(unusable),
            "former_drafts": list(family.former_drafts),
            "context_tokens": engine["context_tokens"],
            "max_context_tokens": engine["max_context_tokens"],
            "activations": engine["activations"],
            "kv_formats": engine["kv_formats"],
            "sampling": {
                "temperature": family.sampling.temperature,
                "top_p": family.sampling.top_p,
                "top_k": family.sampling.top_k,
            },
        }
    return report


def main():
    try:
        engine_facts = json.loads(models.run_engine(["families"], "family report"))
    except models.ModelError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(option_report(engine_facts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
