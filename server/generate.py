"""`splash generate`: a video with sound, or a picture, of a prompt.

The launcher starts this program, which decodes the files it is given,
installs the model (install/diffusion.py) and has the engine make the output:

    build/splash generate MODEL_DIR

It writes the engine one request, a line of JSON and then the pixels and
samples of what the JSON lists, and reads its events, a line of JSON each. Its
own stdout holds the result alone, the output's path or with --json those
events; what it says meanwhile goes to stderr.

With --rewrite the chat model of a running `splash serve` writes the prompt
out instead (rewriting.py), which is the result, and the engine makes nothing.
"""

import argparse
import contextlib
import itertools
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import zlib
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from install import assembly, diffusion, generation_models, models, paths

from . import (
    denoising,
    images,
    references,
    rewriting,
    serve_options,
    supervision,
)
from .references import FRAMES_PER_SECOND, MAX_SECONDS, MAX_SIDE, SIDE, Frames

DEFAULT_SECONDS = 5
SIZE = re.compile(r"(\d{1,5})x(\d{1,5})")


def _model(value):
    if model := generation_models.named(value):
        return model
    raise argparse.ArgumentTypeError(
        f"{value!r} is not one of "
        + ", ".join(m.name for m in generation_models.MODELS)
    )


def _size(value):
    match = SIZE.fullmatch(value)
    size = match and (int(match[1]), int(match[2]))
    sides = range(SIDE, MAX_SIDE + 1, SIDE)
    if not size or any(side not in sides for side in size):
        raise argparse.ArgumentTypeError(
            f"must be WIDTHxHEIGHT in multiples of {SIDE} up to {MAX_SIDE}, "
            "such as 832x480"
        )
    return size


def _seconds(value):
    try:
        seconds = float(value)
    except ValueError:
        seconds = 0
    if not 0 < seconds <= MAX_SECONDS:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most {MAX_SECONDS}")
    return seconds


def _seed(value):
    if not value.isdecimal() or int(value) >= 2**64:
        raise argparse.ArgumentTypeError("must be a whole number below 2^64")
    return int(value)


def _path(value):
    """value as an absolute path, ~ and ~USER expanded; a ~ before no user's
    name is part of a file's."""
    return Path(os.path.expanduser(value)).absolute()


def _file(value):
    path = _path(value)
    # Not Path's own, which raises for a name that is too long.
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"no such file: {value}")
    return path


def _output(value):
    path = _path(value)
    # What a link names is written, not the link.
    if os.path.islink(path):
        path = path.resolve()
    if not os.path.isdir(path.parent):
        raise argparse.ArgumentTypeError(f"no such directory: {path.parent}")
    return path


def _adapter(value):
    """FILE, whose name may hold an = itself, or else FILE=STRENGTH."""
    file, _, strength = value.rpartition("=")
    if not os.path.isfile(_path(value)):
        with contextlib.suppress(ValueError):
            if math.isfinite(float(strength)):
                return _file(file), float(strength)
        if os.path.isfile(_path(file)):
            raise argparse.ArgumentTypeError(
                "must be FILE or FILE=STRENGTH, such as style.safetensors=0.8"
            )
    return _file(value), 1.0


def _keyframe(value):
    """FILE=SECONDS; the file's name may hold an = itself."""
    file, _, seconds = value.rpartition("=")
    with contextlib.suppress(ValueError):
        if float(seconds) >= 0:
            return _file(file), float(seconds)
    raise argparse.ArgumentTypeError("must be FILE=SECONDS, such as cat.png=2.5")


def default_model(references, video=True, among=generation_models.MODELS):
    """The model that runs unless another is named: the first of those that makes
    a video, or else a picture, of what is given; None if none does."""
    return next(
        (
            m
            for m in among
            if m.video == video
            # A video model that takes references makes nothing without one.
            and (m.references == references or m.references and not video)
        ),
        None,
    )


def _alike(model):
    """The models in weights like model's, which a refusal names in its place."""
    return [m for m in generation_models.MODELS if m.quantized == model.quantized]


def add_arguments(parser):
    """The command's arguments, which the launcher checks before it starts
    this program."""
    parser.add_argument("prompt", metavar="PROMPT", help="what to make")
    parser.add_argument(
        "--model",
        type=_model,
        metavar="MODEL",
        help=f"the model to run (default: {default_model(False).name}, or with "
        f"--reference {default_model(True).name}), which the first run installs",
    )
    parser.add_argument(
        "--output",
        type=_output,
        metavar="FILE",
        help="the .mp4 or .png to write (default: named by the time, in this directory)",
    )
    parser.add_argument(
        "--size",
        type=_size,
        metavar="WxH",
        help=f"in multiples of {SIDE} pixels (default: 832x480 for a video, "
        "2048x2048 for an image, 1024x1024 by Z-Image-Turbo, or as many pixels in "
        "the shape of the first one it edits, and by Ideogram that one's very size)",
    )
    parser.add_argument(
        "--seconds",
        type=_seconds,
        metavar="S",
        help=f"a video's length, at most {MAX_SECONDS} (default: {DEFAULT_SECONDS})",
    )
    parser.add_argument(
        "--steps",
        type=int,
        choices=sorted({steps for m in generation_models.MODELS for steps in m.steps}),
        help="in how many steps to make it, fewer being faster (default: "
        f"{generation_models.MODELS[0].steps[0]} for a video)",
    )
    parser.add_argument(
        "--seed",
        type=_seed,
        metavar="N",
        help="which noise to start from, a whole number (default: random)",
    )
    parser.add_argument(
        "--first-frame",
        type=_file,
        metavar="FILE",
        help="an image the video starts from, cropped to its shape",
    )
    parser.add_argument(
        "--last-frame",
        type=_file,
        metavar="FILE",
        help="an image the video ends on, cropped to its shape",
    )
    parser.add_argument(
        "--keyframe",
        type=_keyframe,
        action="append",
        default=[],
        metavar="FILE=SECONDS",
        help="an image the video passes through at that time, cropped to its shape; "
        "repeatable",
    )
    parser.add_argument(
        "--reference",
        type=_file,
        action="append",
        default=[],
        metavar="FILE",
        help="an image, video or sound to make the video from, or an image to edit, "
        "which the prompt calls <Picture 1>, <Video 1> or <Audio 1>, for "
        "Qwen-Image-2.1 <image1> and for Ideogram image 1; repeatable",
    )
    parser.add_argument(
        "--no-snapback",
        action="store_true",
        help="keep all pixels of an edit by Ideogram as the model made them (default: "
        "those that it did not change are the ones of the image it edits)",
    )
    parser.add_argument(
        "--fast-decoder",
        action="store_true",
        help="decode a video's pixels about 4 times as fast, with small faults at "
        "strong edges",
    )
    parser.add_argument(
        "--sparse-attention",
        action="store_true",
        help="denoise a video sooner, the longer and larger the more, with other "
        "details",
    )
    parser.add_argument(
        "--adapter",
        type=_adapter,
        action="append",
        default=[],
        metavar="FILE[=STRENGTH]",
        help="a LoRA of the model, a .safetensors file (default strength: 1); repeatable",
    )
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="make nothing, but have the chat model of a running splash serve write "
        "the prompt out in full, and print it",
    )
    parser.add_argument(
        "--port",
        type=serve_options.parse_port,
        help="that server's, for --rewrite "
        f"(default: SPLASH_PORT or {serve_options.DEFAULT_PORT})",
    )
    parser.add_argument(
        "--attention-activations",
        choices=("int8", "bf16"),
        help="what the model's attention computes in on an M5 or newer: int8 is "
        "faster, and bf16 more exact (default: the model's own, which its file states "
        "for each block)",
    )
    parser.add_argument(
        "--disable-ane",
        action="store_true",
        help="run the model on the GPU alone (default: beside the Neural Engine "
        "where that is faster)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the progress and the result as JSON lines",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="with --json and a model of MiniMax's, name a small image or video "
        "of what is being made after each step",
    )


def check_arguments(parser, args):
    """Refuse arguments that do not go together, and fill in what the model
    decides."""
    model = args.model = args.model or default_model(bool(args.reference))
    if not args.prompt.strip():
        parser.error("the prompt is empty")
    if args.reference and not model.references:
        parser.error(
            f"{model.name} takes no --reference: leave --model out, or name one of "
            + ", ".join(m.name for m in _alike(model) if m.references)
        )
    if model.video and model.references:
        if not args.reference:
            parser.error(
                f"{model.name} needs a --reference: without one, leave --model out"
            )
        if args.first_frame or args.last_frame or args.keyframe:
            parser.error(
                "images to start from, end on or pass through do not go with "
                "--reference: "
                "give the image as a reference, and have the prompt say that the video "
                "starts from <Picture 1> or ends on it"
            )
    if not model.video:
        for flag, value in (
            ("--seconds", args.seconds),
            ("--first-frame", args.first_frame),
            ("--last-frame", args.last_frame),
            ("--keyframe", args.keyframe),
            ("--fast-decoder", args.fast_decoder),
            ("--sparse-attention", args.sparse_attention),
        ):
            if value:
                parser.error(f"{flag} is for a video, and {model.name} makes images")
    if args.no_snapback and not (model.family.snaps_back and args.reference):
        parser.error("--no-snapback is for an image that an Ideogram model edits")
    if args.steps and args.steps not in model.steps:
        made = "a video" if model.video else "an image"
        steps = " or ".join(map(str, model.steps)) or "a fixed number of"
        parser.error(f"{model.name} makes {made} in {steps} steps, not {args.steps}")
    if args.preview and not args.json:
        parser.error("--preview is for --json")
    args.seconds = args.seconds or DEFAULT_SECONDS
    args.placed = _placed(parser, args)
    # An edit takes the shape of its first picture, once that is read (generate), and
    # a caption is written for any shape unless one is asked for.
    if model.video or not (args.reference or (args.rewrite and model.family.captions)):
        args.size = args.size or model.size
    if args.size and math.prod(args.size) > model.max_pixels:
        parser.error(
            f"--size {'x'.join(map(str, args.size))} is more than the "
            f"{model.max_pixels:,} pixels {model.name} makes"
        )
    if args.size and not model.makes(args.size):
        aspect = model.max_aspect
        parser.error(
            f"{model.name} makes no image of --size {'x'.join(map(str, args.size))}: "
            "a side must be from {} to {} pixels".format(*model.sides)
            + (f" and at most {aspect} times the other" if aspect else "")
        )
    if args.rewrite:
        for flag, value, why in (
            ("--output", args.output, "prints the prompt"),
            ("--keyframe", args.keyframe, "writes for a first and a last frame"),
            ("--adapter", args.adapter, "makes nothing"),
            ("--seed", args.seed is not None, "makes nothing"),
            ("--steps", args.steps, "makes nothing"),
            ("--fast-decoder", args.fast_decoder, "makes nothing"),
            ("--no-snapback", args.no_snapback, "makes nothing"),
            ("--attention-activations", args.attention_activations, "makes nothing"),
            ("--sparse-attention", args.sparse_attention, "makes nothing"),
            ("--disable-ane", args.disable_ane, "makes nothing"),
            ("--preview", args.preview, "makes nothing"),
        ):
            if value:
                parser.error(f"--rewrite {why}, and takes no {flag}")
        if not model.rewrites:
            parser.error(
                f"--rewrite writes no prompt for {model.name}: leave it out, or name "
                "one of " + ", ".join(m.name for m in _alike(model) if m.rewrites)
            )
        args.port = serve_options.chosen_port(parser, args.port)
        return
    if args.port is not None:
        parser.error("--port is for --rewrite, which asks the server there")
    suffix, other = (".mp4", ".png") if model.video else (".png", ".mp4")
    if args.output is None:
        # To the microsecond, as two can be asked for in the same second.
        name = datetime.now().strftime(f"splash-%Y%m%d-%H%M%S-%f{suffix}")
        args.output = Path(name).absolute()
    elif args.output.suffix.lower() != suffix:
        advice = f"end the name in {suffix}"
        if args.output.suffix.lower() == other:
            maker = default_model(bool(args.reference), not model.video, _alike(model))
            advice = f"for a {other} file, name --model {maker.name}"
        parser.error(
            f"{model.name} makes a {suffix} file, not {args.output.name}: {advice}"
        )
    if not os.access(args.output.parent, os.W_OK):
        parser.error(f"cannot write to {args.output.parent}")
    try:
        # Whether a file that is there can be replaced, before the work.
        args.output.open("r+b").close()
    except FileNotFoundError:
        pass
    except OSError as error:
        parser.error(f"cannot write {args.output}: {error.strerror}")
    if args.seed is None:
        args.seed = secrets.randbits(32)
    if model.steps:
        args.steps = args.steps or model.steps[0]


def frame_count(seconds):
    """The fewest frames that last as long, of the 17 n + 5 a model makes."""
    return math.ceil((seconds * FRAMES_PER_SECOND - 5) / 17) * 17 + 5


def _placed(parser, args):
    """(frame, file) of each picture the video passes through, in their order.

    One at a time of its own goes to the nearest frame that ends a latent, as
    the first and the last do: of every 17 frames the first is a latent, and
    each four after it. Inside one, where things move fast, the video came out
    4 dB further from the picture."""
    last = frame_count(args.seconds) - 1
    ends = [frame for frame in range(last + 1) if frame % 17 % 4 == 0]
    placed = []
    if args.first_frame:
        placed.append((0, args.first_frame))
    if args.last_frame:
        placed.append((last, args.last_frame))
    for file, seconds in args.keyframe:
        if seconds > args.seconds:
            parser.error(
                f"{file} is at {seconds:g} seconds, past the end of a video of "
                f"{args.seconds:g}"
            )
        frame = min(ends, key=lambda end: abs(end - seconds * FRAMES_PER_SECOND))
        placed.append((frame, file))
    placed.sort()
    for (frame, file), (following, other) in itertools.pairwise(placed):
        if frame == following:
            parser.error(
                f"{file} and {other} fall on the same frame: put them a quarter of a "
                "second apart"
            )
    return placed


def read_keyframes(args):
    """(frame, its picture) of each picture the video passes through, scaled to
    cover the video's size and cropped about its centre."""
    from PIL import Image, ImageOps

    keyframes = []
    for frame, path in args.placed:
        picture = references.read_picture(path, max(args.size))
        if picture is None:
            raise models.ModelError(references.not_a_picture(path))
        picture = images.over_white(picture)
        fitted = ImageOps.fit(picture, args.size, Image.Resampling.LANCZOS)
        keyframes.append((frame, Frames.of(fitted)))
    return keyframes


def read_references(args, frames, report):
    """args' references as its model takes them. Reports how many are read, as
    a long video takes a while, and then what the prompt calls each."""
    files, given = args.reference, []

    def progress():
        done, total = len(given), len(files)
        report({"event": "progress", "stage": "read", "done": done, "total": total})

    if args.model.video:
        reading = references.for_video(files, args.size, frames)
    else:
        reading = args.model.family.pictures(files) if files else ()
    if files:
        progress()
    for reference in reading:
        given.append(reference)
        progress()
    for reference in given:
        path, labels = str(reference.path), reference.labels
        report({"event": "reference", "path": path, "labels": labels})
    return given


def read_adapters(files):
    """The files of LoRAs and the strength of each, times the scale of one that
    diffusers wrote: it states that in the file's metadata, and the engine reads
    the tensors alone, among them the .alpha that other tools write."""
    from safetensors import SafetensorError, safe_open

    adapters = []
    for path, strength in files:
        # safe_open says of a file that may not be read that there is none.
        path.open("rb").close()
        try:
            with safe_open(path, framework="np") as file:
                metadata = file.metadata() or {}
        except SafetensorError as error:
            raise models.ModelError(f"adapter {path} does not open: {error}") from None
        try:
            stated = json.loads(metadata.get("lora_adapter_metadata", "{}"))
            # A pipeline's names each say of which of its models they are.
            lora = {name.removeprefix("transformer."): stated[name] for name in stated}
            if lora.get("rank_pattern") or lora.get("alpha_pattern"):
                raise models.ModelError(
                    f"adapter {path} scales some modules differently, by the "
                    "rank_pattern or alpha_pattern in its metadata, which Splash "
                    "does not read"
                )
            if "lora_alpha" in lora:
                rank = math.sqrt(lora["r"]) if lora.get("use_rslora") else lora["r"]
                strength *= lora["lora_alpha"] / rank
            if not math.isfinite(strength):  # json reads NaN and Infinity
                raise ValueError
        except (
            ArithmeticError,
            AttributeError,
            KeyError,
            RecursionError,
            TypeError,
            ValueError,
        ):
            raise models.ModelError(
                f"adapter {path} states its scale in metadata that cannot be read"
            ) from None
        adapters.append((path, strength))
    return adapters


def prompt_tokens(directory, shown):
    """The tokens the text encoder reads of each part of `shown`: a text
    tokenized alone, and of Frames a token for every SIDE x SIDE. directory
    holds Qwen3's tokenizer.json and, of a release that adds tokens to it, the
    tokenizer_config.json that names them."""
    from tokenizers import Tokenizer

    from .tokenization import tokenizable

    path = directory / "tokenizer.json"
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as error:  # tokenizers raises no class of its own
        raise models.ModelError(f"tokenizer {path} does not open: {error}") from None
    if (config := directory / "tokenizer_config.json").is_file():
        added = models.read_json(config)["additional_special_tokens"]
        tokenizer.add_special_tokens(added)

    def encode(text):
        return tokenizer.encode(tokenizable(text), add_special_tokens=False).ids

    start, pad, end = encode("<|vision_start|><|image_pad|><|vision_end|>")
    return [
        [start, *[pad] * (part.width * part.height // SIDE**2), end]
        if isinstance(part, Frames)
        else encode(part)
        for part in shown
    ]


def noise_seed(args, given):
    """The seed of the noise the output starts from: args' own, or for an edit
    one made of that and of its pictures. From the very noise a picture was made
    from, Qwen-Image-2.1 edits it oversharpened and oversaturated, and a seed
    given again for the edit would draw that noise."""
    seed = args.seed
    if not args.model.video:
        for reference in given:
            seed = zlib.crc32(reference.frames.pixels[0], seed)
    return seed


def restored(args, given):
    """What an edit by Ideogram is brought back to from the size it is made at: the
    first picture as it was given, unless a size is asked for that is not that one's.
    It takes the pixels too that it did not change, but with --no-snapback the size
    alone. None of any other output."""
    if not (given and args.model.family.snaps_back):
        return None
    first = given[0]
    if args.size not in (None, first.size):
        return None
    return replace(first.whole, pixels=()) if args.no_snapback else first.whole


def prompt_parts(family, installation, parts, edits):
    """The tokens of the family's text ahead of `parts`, whose states the denoiser
    does not get, and of each of those, the last of which is the prompt, as
    prompt_tokens has them."""
    parts = [*parts]
    # Joined to the texts they touch: the end of a line and the blank lines a
    # prompt may start with are one token.
    parts[0] = family.before + parts[0]
    after = family.after_edit if edits else None
    parts[-1] += family.after if after is None else after
    return prompt_tokens(installation / "tokenizer", [family.system, *parts])


def too_long(model, parts):
    """What is said of a prompt of these tokens that is longer than the model reads;
    None of any other."""
    read, most = sum(map(len, parts)), model.family.max_tokens
    if not most or read <= most:
        return None
    return (
        f"the prompt is {read:,} tokens long, and {model.name} reads {most:,}: "
        "shorten it"
    )


def request(args, installation, frames, keyframes, given, whole):
    """The engine's request (runtime/diffusion/Request.hpp): its line, and the
    pixels and samples that follow it. The text encoder reads the keyframes
    too, as the prompt's pictures. `whole` is what the output is brought back to
    (restored)."""
    model, (width, height) = args.model, args.size
    size = {"width": width, "height": height}
    adapters = args.adapter
    pixels = (
        generation_models.FAST_PIXELS
        if args.fast_decoder
        else "pixels/model.safetensors"
    )
    renoise = False
    if adapter := model.adapter(args.steps):
        steps = denoising.adapter_steps(adapter)
        renoise = adapter.renoise
        own = [(installation / path, strength) for path, strength in adapter.loras]
        adapters = own + adapters
    elif model.levels:
        steps = denoising.listed_steps(model.levels)
    elif model.schedule:
        steps = denoising.scheduled_steps(model.schedule, args.size)
    else:
        steps = denoising.stated_steps(installation / "denoiser/model.safetensors")
    shown = []
    for number, (_, picture) in enumerate(keyframes, 1):
        shown += [f"<Picture {number}>: ", picture]
    for reference in given:
        shown += reference.shown
    pictures = [part for part in shown if isinstance(part, Frames)]
    parts = prompt_parts(model.family, installation, [*shown, args.prompt], bool(given))
    if refusal := too_long(model, parts):
        raise models.ModelError(refusal)
    header = {
        "tokens": [token for part in parts for token in part],
        # Those first ones whose states the denoiser does not get.
        "unread": len(parts[0]),
        "pictures": [picture.listed() for picture in pictures],
        **size,
        "frames": frames,
        "keyframes": [{"frame": frame, **size} for frame, _ in keyframes],
        # A sample is four bytes left and four right.
        "references": [
            {**reference.frames.listed(), "samples": len(reference.sound) // 8}
            for reference in given
        ],
        "restored": whole and whole.listed(),
        "pixels": str(installation / pixels),
        "adapters": [
            {"path": str(path), "strength": strength} for path, strength in adapters
        ],
        "steps": steps,
        "renoise": renoise,
        "seed": noise_seed(args, given),
        # None for what the model's file states of each block.
        "attention_activations": args.attention_activations,
        "sparse_attention": args.sparse_attention,
        "ane": not args.disable_ane,
        "preview": args.preview and model.previews,
        "output": str(args.output),
    }
    payload = [frame for picture in pictures for frame in picture.pixels]
    payload += [frame for _, picture in keyframes for frame in picture.pixels]
    for reference in given:
        payload += [*reference.frames.pixels, reference.sound]
    if whole:
        payload += whole.pixels
    return header, payload


def run_engine(installation, header, payload, report):
    """Have the engine make one request of the installed model: header, and
    the bytes of what it lists, a list this empties once the engine has them,
    as it fits the model into the memory that is free. Report each of its
    events, up to the one that ends the request, and return that one. A stop is
    passed on as SIGINT, and waits for the engine to end."""
    # The engine shares this program's process group, so that a stop of the group
    # (Ctrl+C, the app) or its kill takes it too; that it gets SIGINT from here
    # as well then changes nothing.
    with subprocess.Popen(
        [str(paths.BINARY), "generate", str(installation)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=paths.engine_environment(),
    ) as engine:
        try:
            # An engine that ends before it has read it all says why, in an
            # event or, if it cannot start, on stderr.
            with contextlib.suppress(BrokenPipeError):
                engine.stdin.write(json.dumps(header).encode() + b"\n")
                engine.stdin.writelines(payload)
                engine.stdin.flush()
            payload.clear()
            for line in engine.stdout:
                event = json.loads(line)
                report(event)
                if event["event"] in ("done", "error"):
                    return event
        except BaseException:
            engine.send_signal(signal.SIGINT)
            raise
        finally:
            # Not through its buffer, which would write what an engine that has
            # ended left unread, and fail.
            engine.stdin.raw.close()
    status = engine.returncode
    # 0, without a word, once somebody else has stopped it.
    reason = supervision.exit_reason(status) if status else "the engine was stopped"
    event = {"event": "error", "message": reason, "fault": "engine"}
    report(event)
    return event


def rewrite(args, installation, frames, keyframes, given, report):
    """Have the chat model of the server on args' port write the prompt out by
    the model's own texts, report it and return that event."""
    model, texts = args.model, installation / "rewriting"
    print(
        f"Asking the chat model on port {args.port} for the prompt",
        file=sys.stderr,
        flush=True,
    )
    ratio = warning = None
    if model.video:
        seconds = frames / FRAMES_PER_SECOND
        prompt = rewriting.video(
            args.port, texts, args.prompt, args.size, seconds, keyframes, given
        )
    else:
        if model.family.captions:
            prompt, ratio = rewriting.caption(args.port, args.prompt, given, args.size)
        elif given:
            prompt, ratio = rewriting.edit(
                args.port, texts, args.prompt, given, args.size
            )
        else:
            prompt, ratio = rewriting.picture(args.port, texts, args.prompt)
        # The size of that shape in as many pixels, as MiniMax rounds it, unless an
        # edit has it already.
        shape = tuple(map(int, ratio.split(":")))
        area = math.prod(args.size or model.size)
        width, height = model.size_in_shape(shape, area)
        size = f"such as --size {width}x{height}"
        if max(shape) > (model.max_aspect or math.inf) * min(shape):
            size = f"to which --size {width}x{height} is the nearest"
        if given and model.family.snaps_back and not args.size:
            first = given[0].size
            if shape[0] * first[1] == shape[1] * first[0]:
                size = "as an edit has without a --size"
        print(
            f"Written for an image of {ratio}, {size}",
            file=sys.stderr,
            flush=True,
        )
        if model.family.max_tokens:
            parts = prompt_parts(model.family, installation, [prompt], bool(given))
            warning = too_long(model, parts)
    event = {"event": "rewritten", "prompt": prompt, "ratio": ratio}
    if warning:
        print(f"warning: {warning}", file=sys.stderr, flush=True)
        event["warning"] = warning
    report(event)
    return event


class Report:
    """Tells a generation's events: as JSON lines on stdout, or for a person,
    the output's path on stdout and the rest on stderr, its progress one line
    on a terminal and in a log a line for each stage. A reader that has gone
    stops the generation, as SIGPIPE would."""

    STAGES = {
        "read": "Reading the files",
        "text": "Reading the prompt",
        "denoise": "Denoising",
        "decode": "Decoding",
        "write": "Writing",
    }

    def __init__(self, as_json):
        self.as_json = as_json
        self.terminal = sys.stderr.isatty()
        self.stage = None

    def __call__(self, event):
        try:
            self._tell(event)
        except BrokenPipeError:
            raise models.Stopped(signal.SIGPIPE) from None

    def _tell(self, event):
        if self.as_json:
            print(json.dumps(event), flush=True)
        elif event["event"] == "progress":
            self._progress(event["stage"], event["done"], event["total"])
        elif event["event"] == "reference":
            self.close()
            labels = ", its sound ".join(event["labels"])
            print(f"{event['path']} is {labels}", file=sys.stderr)
        else:
            self.close()
            if event["event"] == "error":
                print(f"error: {event['message']}", file=sys.stderr)
            elif event["event"] == "rewritten":
                print(event["prompt"])
            else:
                print(f"Done in {event['seconds']:.1f} s", file=sys.stderr)
                print(event["output"])

    def _progress(self, stage, done, total):
        label = self.STAGES[stage]
        if self.terminal:
            line = f"\r{label}: {100 * done // total}%\033[K"
            print(line, end="", file=sys.stderr, flush=True)
        elif stage != self.stage:
            print(label, file=sys.stderr, flush=True)
        self.stage = stage

    def close(self):
        """End the terminal's line, if one is open."""
        if self.terminal and self.stage:
            print(file=sys.stderr)
        self.stage = None


def generate(args, report):
    """Make args' output or rewrite its prompt, installing its model first, and
    return the event that ended it."""
    frames = frame_count(args.seconds) if args.model.video else 1
    # Before a download: a file may not decode, and no chat model be there.
    args.adapter = read_adapters(args.adapter)
    keyframes = read_keyframes(args)
    given = read_references(args, frames, report)
    whole = restored(args, given)
    # With --rewrite the chat model finds the shape.
    if args.size is None and not args.rewrite:
        first = given[0]
        if args.model.family.snaps_back:
            args.size = first.frames.width, first.frames.height
        else:
            pixels = math.prod(args.model.size)
            args.size = references.size_in_shape(first.size, pixels)
        if max(args.size) > MAX_SIDE:
            width, height = first.size
            raise models.ModelError(
                f"{first.path} is {width}x{height}, too long for the default size: "
                "crop it, or give a --size"
            )
    if args.rewrite:
        pictures = bool(keyframes) or any(reference.picture for reference in given)
        rewriting.check_server(args.port, pictures)
    selection = models.Selection.of(paths.MODELS, args.model.name)
    progress = sys.stdout if args.json else None
    with contextlib.redirect_stdout(sys.stderr):
        diffusion.prepare(selection, progress, args.steps)
        installation, held = assembly.hold(selection.link)
    with held:
        if args.rewrite:
            return rewrite(args, installation, frames, keyframes, given, report)
        header, payload = request(args, installation, frames, keyframes, given, whole)
        # Held by the payload alone, which run_engine lets go.
        del keyframes, given, whole
        made = header["restored"] or header
        print(
            f"Making {args.output.name}: {made['width']}x{made['height']}, "
            f"{frames} frame{'s' if frames > 1 else ''}, seed {args.seed}",
            file=sys.stderr,
            flush=True,
        )
        return run_engine(installation, header, payload, report)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="splash generate", allow_abbrev=False)
    add_arguments(parser)
    args = parser.parse_args(argv)
    check_arguments(parser, args)
    report = Report(args.json)
    try:
        models.take_stop_signals()
        try:
            event = generate(args, report)
        except (models.ModelError, OSError) as error:
            event = {"event": "error", "message": str(error)}
            report(event)
    except models.Stopped as stop:
        report.close()
        return 128 + stop.number
    return int(event["event"] == "error")


if __name__ == "__main__":
    models.leave(main())
