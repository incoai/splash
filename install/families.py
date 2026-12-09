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
from server.chat_format import FLINT, HY4, INKLING2, QWEN, ChatFormat
from server.images import HY4_IMAGES, INKLING_IMAGES, QWEN_IMAGES, ImageFormat

from . import models


@dataclass(frozen=True)
class SamplingDefaults:
    """The sampling a family's publisher recommends for its models, which a
    request gets for each of these fields it leaves out."""

    temperature: float
    top_p: float
    top_k: int


# What Qwen publishes with its models (generation_config.json): temperature
# 1.0, top_p 0.95, top_k 20.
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
# What Hy4-flash's GGUF release states (general.sampling.temp, top_p, top_k):
# temperature 0.9 over every token.
HY4_SAMPLING = SamplingDefaults(temperature=0.9, top_p=1.0, top_k=0)


@dataclass(frozen=True)
class ModelFamily:
    # The family's name, as the engine names it (each target layout's family,
    # runtime/model/Qwen3_8.hpp, Qwen3_6Moe.hpp, Qwen4Exp.hpp, Flint.hpp and
    # Inkling2Loop.hpp).
    name: str
    # The repository of the DFlash2 draft released for the family, as its
    # release publishes it (config.json and BF16 safetensors). Installations
    # follow its default branch as they follow the target's. None while no
    # draft is released for the family: an installation decodes without one
    # unless --draft-model names one.
    draft_repo: str | None
    # How the family's model reasons and calls tools, and the tokens it
    # shares with the engine (server/chat_format.py).
    chat_format: ChatFormat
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
    # last, whose projections preparation keeps in Q8_0.
    image_format: ImageFormat = QWEN_IMAGES
    projectors: tuple[str, ...] = ("BF16", "F32", "F16")
    # Whether a source whose tower the installer refuses serves text, with
    # the refusal noted, rather than being refused: Inkling 2's, many of whose
    # conversions hold no tower, and which 1.7.2 served as text only. Another
    # family's such source asks for --language-only.
    text_fallback: bool = False
    # Whether the family drafts from GGUFs (Hy4-flash): a DFly2 draft, the
    # one hy4-dfly*.gguf file of a repository or a local file, beside the
    # target's embedded MTP block or alone on a GGUF without one; or an MTP
    # block alone, the target's own or another GGUF's. Its installations may
    # start without a draft (--draft-model none). Every other family's start
    # needs its DFlash2 draft (draft/).
    gguf_drafts: bool = False
    # The target KV format the engine gives the family's models without
    # --kv-format (runtime/engine, the per-family default), which the app
    # names as the option's default: int8, and bf16 for Hy4-flash, whose
    # INT8 pages cost a little quality on long texts (docs/server.md).
    kv_format: str = "int8"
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
        text_fallback=True,
    ),
    # An installation decodes with the target's embedded MTP block, or with
    # DFly2 beside it (or alone, on a GGUF without the block) when
    # --draft-model names one.
    ModelFamily(
        "Hy4-flash",
        None,
        HY4,
        HY4_SAMPLING,
        image_format=HY4_IMAGES,
        gguf_drafts=True,
        kv_format="bf16",
    ),
)


def named(name):
    """The family called name, or None."""
    return next((family for family in FAMILIES if family.name == name), None)


# The fact a model's family must have for an option of the launcher's own,
# beside the shared ones (serve_options.SERVE_OPTIONS), to act on it, as
# ServeOption.needs names one: --language-only leaves out a vision tower.
LAUNCHER_NEEDS = {"--language-only": "vision"}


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
    values they take, and the one they take without --kv-format; and the
    sampling a request of them gets where it names none."""
    needs = {
        option.flag: option.needs
        for option in serve_options.SERVE_OPTIONS
        if option.needs is not None
    } | LAUNCHER_NEEDS
    report = {}
    for family in FAMILIES:
        engine = engine_facts[family.name]
        facts = engine | {
            "vision": family.vision,
            "reasoning_switch": family.chat_format.reasoning_switch,
            "prompt_switches_reasoning": family.chat_format.prompt_switches_reasoning,
            "loops": family.loops,
            # A budget caps the reasoning a generation prompt opens, and a
            # model that opens its reasoning itself (think_start_ids).
            "thinking_budget": family.chat_format.prompt_switches_reasoning
            or bool(family.chat_format.think_start_ids),
        }
        report[family.name] = {
            "unusable": [flag for flag, fact in needs.items() if not facts[fact]],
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
            "kv_format": family.kv_format,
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
