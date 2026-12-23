"""OpenAI's Images and Videos APIs, over the models of `splash generate`.

A request's fields become that command's arguments, which its own parser checks
here before the command runs, as the launcher has it do (server/generate.py). A
request names no file of this Mac but an adapter, by its name in the folder the
server was given: other files come with it, and go to its job's folder.
"""

import argparse
import base64
import mimetypes
import re
import struct
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePath

from install import diffusion, generation_models, paths
from install.models import Selection

from .. import generate
from ..errors import APIError
from ..images import decode_base64
from ..multipart import MAX_PARTS, File

VIDEO_PATH = re.compile(r"/v1/videos/(video_[0-9a-f]+)")
CONTENT_PATH = re.compile(r"/v1/videos/(video_[0-9a-f]+)/content")
# OpenAI's own limit; a program's arguments hold at most 1 MB.
MAX_PROMPT = 32_000
# A stream that has nothing new to tell says the same again after so long, by which
# its client knows that it is alive.
TOLD_AGAIN_SECONDS = 2.0
# How many videos OpenAI lists unless asked, and at most.
LISTED, MAX_LISTED = 20, 100
# A field's name, in a form also with [] for one of several and with the key of an
# object, input_reference[image_url], as OpenAI's SDKs send them.
FIELD = re.compile(r"(\w+)(?:\[\w*\])*")
# The suffix of a WAV by those of its types that mimetypes does not know.
WAV = dict.fromkeys(("audio/wave", "audio/vnd.wave", "audio/x-pn-wav"), ".wav")
# Fields that nothing here depends on: who asks, how strictly OpenAI is to judge
# it, and the timeout that the server reads (Frontend.request_deadline).
IGNORED = ("user", "safety_identifier", "moderation", "timeout")


def _options(*names):
    return {name: f"--{name.replace('_', '-')}" for name in names}


@dataclass(frozen=True)
class Endpoint:
    """What a path makes, and the fields it takes besides prompt and model."""

    # What its jobs make, "image" or "video", and the file they make it in.
    kind: str
    output: str
    # The option of the command that each of its fields sets, of those that hold
    # files, of those that hold text and of those that are true or false.
    files: dict[str, str]
    texts: dict[str, str]
    flags: dict[str, str] = field(default_factory=dict)
    # Fields of OpenAI's that choose what Splash does not, and the values that
    # ask for what it does.
    fixed: dict[str, tuple[str, ...]] = field(default_factory=dict)


PICTURES = Endpoint(
    "image",
    "output.png",
    files={},
    texts=_options("size", "steps", "seed", "adapter", "attention_activations"),
    flags=_options("disable_ane"),
    fixed={
        "n": ("1",),
        "quality": ("auto", "standard"),
        "background": ("auto",),
        "output_format": ("png",),
        "response_format": ("b64_json",),
        "partial_images": ("0",),
    },
)
# In a form image, or image[] for several; in JSON OpenAI has images.
EDITS = Endpoint(
    "image",
    "output.png",
    files={"image": "--reference", "images": "--reference"},
    texts=PICTURES.texts,
    flags={**PICTURES.flags, **_options("no_snapback")},
    fixed=PICTURES.fixed,
)
VIDEOS = Endpoint(
    "video",
    "output.mp4",
    # input_reference is OpenAI's name for the frame a video starts from.
    files={
        "input_reference": "--first-frame",
        **_options("first_frame", "last_frame", "reference"),
    },
    texts=_options(
        "size", "seconds", "steps", "seed", "adapter", "attention_activations"
    ),
    flags=_options("fast_decoder", "sparse_attention", "disable_ane"),
)
# Options that may be given more than once.
SEVERAL = ("--reference", "--adapter")


class _Parser(argparse.ArgumentParser):
    """The command's parser for a job, which refuses by the names of a request's
    fields."""

    def __init__(self, job):
        super().__init__(add_help=False, allow_abbrev=False)
        self.job = job
        generate.add_arguments(self)

    def error(self, message):
        message = re.sub(r"^argument (\S+):", r"\1", message)
        raise APIError(400, self.job.told(message))


def installed(model, steps=None):
    return diffusion.installed(Selection.of(paths.MODELS, model.name), steps)


def models():
    """The models a request may name: those that are installed."""
    return [model for model in generation_models.MODELS if installed(model)]


def listed_models():
    """Their entries in /v1/models."""
    return [listed(model) for model in models()]


def listed(model):
    asked = _asked(model)
    return {
        "id": model.name,
        "object": "model",
        "created": 0,
        "owned_by": "splash",
        "input_modalities": ["text"]
        + (["image"] if asked["picture"] else [])
        + (["video", "audio"] if model.video and model.references else []),
        "output_modalities": ["video" if model.video else "image"],
        "generation": asked,
    }


def _asked(model):
    """What a request may ask a model for, as the page that makes images and
    videos offers it (create.html)."""
    if model.video:
        name = "reference" if model.references else "first_frame"
        picture = {"field": name, "required": model.references}
    else:
        picture = {"field": "image", "required": False} if model.references else None
    return {
        "title": model.title,
        "weights": "INT8" if model.quantized else "BF16",
        # The default first; none of a model whose file alone says how many.
        "steps": [
            {"steps": steps, "installed": installed(model, steps)}
            for steps in model.steps
        ],
        "size": "x".join(map(str, model.size)),
        "max_pixels": model.max_pixels,
        "picture": picture,
        "license": {
            "url": model.license,
            "notice": model.family.notice,
            "limits_use": model.family.limits_use,
        },
    }


def post_picture(exchange, body, deadline):
    _answer_picture(exchange, body, PICTURES, "image_generation", deadline)


def post_edit(exchange, body, deadline):
    _answer_picture(exchange, body, EDITS, "image_edit", deadline)


def _answer_picture(exchange, body, endpoint, event, deadline):
    """Answer with the picture once it is made, or with a stream of events, the
    last of which has it, by the names OpenAI has for them after `event`. It is
    given up where the client leaves or the deadline passes before."""
    streams = _streams(body)
    job = _new_job(exchange, body, endpoint)

    def completed():
        made = _made(job)
        return {"created_at": int(job.completed_at), "made_in": job.made_in, **made}

    try:
        if streams:
            stream(
                exchange, job.ended, event, deadline, lambda: _progress(job), completed
            )
            return
        exchange.wait(job.ended, deadline)
        picture = _made(job)
    finally:
        exchange.generation_jobs.remove(job)
    encoded = picture.pop("b64_json")
    exchange.send_json(
        200,
        {"created": int(job.completed_at), "data": [{"b64_json": encoded}], **picture},
    )


def _made(job):
    """The picture of a job that has ended, and what it is, as both answers have it."""
    job.check()
    picture = job.made
    # A PNG's header begins with its size.
    width, height = struct.unpack(">II", picture[16:24])
    return {
        "b64_json": base64.b64encode(picture).decode(),
        "output_format": "png",
        "size": f"{width}x{height}",
        "model": job.args.model.name,
        "seed": job.args.seed,
    }


def _streams(body):
    """Take out of the body whether it asks for a stream of events."""
    values = _values("stream", body.pop("stream", []))
    if any(value not in ("true", "false") for value in values):
        raise APIError(400, "stream must be true or false")
    return values[-1:] == ["true"]


def _progress(job):
    """How far a job is, as the events of a picture tell it."""
    return {
        "status": job.status,
        "progress": job.progress,
        "stage": job.stage,
        "step": job.step,
        "steps": job.args.steps,
    }


def stream(exchange, ended, event, deadline, state, completed):
    """Answer with events: `event`.progress with the state each time that changes,
    and once `ended` is set `event`.completed, or the error that completed raises."""
    told, told_at = None, 0

    def send(name, fields):
        exchange.event_sse(f"{event}.{name}", {"type": f"{event}.{name}", **fields})

    def tell():
        nonlocal told, told_at
        now = time.monotonic()
        if (new := state()) != told or now - told_at >= TOLD_AGAIN_SECONDS:
            told, told_at = new, now
            send("progress", new)

    exchange.start_event_stream()
    tell()
    try:
        exchange.wait(ended, deadline, tell)
        send("completed", completed())
    except APIError as error:
        exchange.sse_error(error)


def post_video(exchange, body, deadline):
    """Answer with the job at once, or with a stream of events that each have it as
    it then is. With that the job is the client's as a picture is: it is given up
    where the client leaves or the deadline passes before it has ended."""
    streams = _streams(body)
    job = _new_job(exchange, body, VIDEOS)
    if not streams:
        exchange.send_json(200, _video(job))
        return

    def completed():
        job.check()
        return _video(job)

    try:
        stream(exchange, job.ended, "video", deadline, lambda: _video(job), completed)
    finally:
        if not job.ended.is_set():
            exchange.generation_jobs.remove(job)


def get_videos(exchange):
    """A page of the videos, the newest first unless asked otherwise."""
    query = exchange.query
    jobs = exchange.generation_jobs.of_kind("video")
    order = query.get("order", "desc")
    if order not in ("asc", "desc"):
        raise APIError(400, "order must be asc or desc")
    if order == "desc":
        jobs.reverse()
    if (after := query.get("after")) is not None:
        ids = [job.id for job in jobs]
        if after not in ids:
            raise _no_video()
        jobs = jobs[ids.index(after) + 1 :]
    limit = query.get("limit", str(LISTED))
    if limit not in map(str, range(1, MAX_LISTED + 1)):
        raise APIError(400, f"limit must be a whole number from 1 to {MAX_LISTED}")
    page = [_video(job) for job in jobs[: int(limit)]]
    exchange.send_json(
        200,
        {
            "object": "list",
            "data": page,
            "first_id": page[0]["id"] if page else None,
            "last_id": page[-1]["id"] if page else None,
            "has_more": len(page) < len(jobs),
        },
    )


def get_video(exchange, video_id):
    exchange.send_json(200, _video(_job(exchange, video_id)))


def get_content(exchange, video_id):
    if exchange.query.get("variant", "video") != "video":
        raise APIError(400, "variant must be video")
    job = _job(exchange, video_id)
    if job.status == "failed":
        raise APIError(409, f"the video failed: {job.error.message}", "video_not_ready")
    if job.status != "completed":
        status = job.status.replace("_", " ")
        raise APIError(409, f"the video is {status}", "video_not_ready")
    if (video := job.made) is None:
        # Deleted since.
        raise _no_video()
    exchange.send_file(video, "video/mp4")


def delete_video(exchange, video_id):
    exchange.generation_jobs.remove(_job(exchange, video_id))
    exchange.send_json(
        200, {"id": video_id, "object": "video.deleted", "deleted": True}
    )


def _job(exchange, video_id):
    for job in exchange.generation_jobs.of_kind("video"):
        if job.id == video_id:
            return job
    raise _no_video()


def _no_video():
    return APIError(404, "video not found", "not_found_error")


def _video(job):
    """A job as OpenAI's Videos API shows one."""
    args, error = job.args, job.error
    return {
        "id": job.id,
        "object": "video",
        "model": args.model.name,
        "status": job.status,
        "progress": job.progress,
        "created_at": int(job.created_at),
        "completed_at": job.completed_at and int(job.completed_at),
        "expires_at": None,
        "error": error and {"code": error.code, "message": error.message},
        "prompt": args.prompt,
        "size": "x".join(map(str, args.size)),
        "seconds": f"{args.seconds:g}",
        "steps": args.steps,
        "seed": args.seed,
        "stage": job.stage,
        "step": job.step,
        "made_in": job.made_in,
    }


def _new_job(exchange, body, endpoint):
    """The job that a request asks for, which waits for its turn."""
    jobs = exchange.generation_jobs
    options = {**endpoint.files, **endpoint.texts, **endpoint.flags}
    given = _given(body, endpoint, options)
    prompt, asked = (given.pop(name, [""])[0] for name in ("prompt", "model"))
    if len(prompt) > MAX_PROMPT:
        raise APIError(400, f"prompt must be at most {MAX_PROMPT:,} characters")
    # No program's argument holds a NUL or half a surrogate pair.
    if re.search("[\0\ud800-\udfff]", prompt):
        raise APIError(400, "prompt must be valid Unicode text")
    references = any(options[name] == "--reference" for name in given)
    if endpoint is EDITS and not references:
        raise APIError(400, "image is required")
    model = _model(asked, endpoint.kind == "video", references)
    with jobs.new(endpoint.kind) as job:
        arguments = ["--json", f"--model={model.name}"]
        arguments.append(f"--output={job.folder / endpoint.output}")
        for name, values in given.items():
            for number, value in enumerate(values, 1):
                if isinstance(value, File):
                    file = f"{name}-{number}" if len(values) > 1 else name
                    path = job.write(file, _suffix(value), value.data)
                    arguments.append(f"{options[name]}={path}")
                elif name not in endpoint.flags:
                    arguments += _arguments(job, options[name], value)
                elif value == "true":
                    arguments.append(options[name])
                elif value != "false":
                    raise APIError(400, f"{name} must be true or false")
        parser = _Parser(job)
        job.args = parser.parse_args([*arguments, "--", prompt])
        generate.check_arguments(parser, job.args)
        if not installed(model, steps := job.args.steps):
            raise APIError(
                404,
                f"model {model.name} is not installed for {steps} steps: splash "
                "generate installs what they need with their first use",
                "model_not_found",
            )
        if "seed" not in given:
            # The one just chosen, which the answer names.
            arguments.append(f"--seed={job.args.seed}")
        job.arguments = [*arguments, "--", prompt]
    # The files are on the disk now.
    exchange.release_body()
    return job


def _given(body, endpoint, options):
    """The values of each field that sets something, Files of those that hold
    files and texts of the others. It takes them out of the body, so that a
    file's bytes are held once."""
    given, times = {}, Counter()
    for key in [*body]:
        match = FIELD.fullmatch(key)
        name = match[1] if match else key
        values = _values(name, body.pop(key))
        if name in IGNORED or not values:
            continue
        if name in endpoint.fixed:
            if any(value not in endpoint.fixed[name] for value in values):
                only = " or ".join(endpoint.fixed[name])
                raise APIError(400, f"{name} must be {only}")
            continue
        if name not in ("prompt", "model", *options):
            raise APIError(400, f"{name} is not supported")
        option = options.get(name, name)
        times[option] += len(values)
        if times[option] > 1 and option not in SEVERAL:
            raise APIError(400, f"{name} is given more than once")
        if times[option] > MAX_PARTS:
            raise APIError(400, f"{name} is given more than {MAX_PARTS} times")
        if name in endpoint.files:
            values = [_file(name, value) for value in values]
        elif any(isinstance(value, File) for value in values):
            raise APIError(400, f"{name} must be text")
        given.setdefault(name, []).extend(values)
    return given


def _values(name, value):
    """A field's values as a form has them, texts and Files, of a form's field or
    of a JSON body's."""
    if isinstance(value, list):
        return [each for item in value for each in _values(name, item)]
    if isinstance(value, dict) and "image_url" in value:
        return _values(name, value["image_url"])
    if isinstance(value, bool):
        return [str(value).lower()]
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, (str, File)):
        return [value]
    raise APIError(400, f"{name} must be text, a number or a data: URL")


def _file(name, value):
    if isinstance(value, File):
        return value
    header, _, encoded = value.partition(",")
    content_type, *parameters = header.removeprefix("data:").split(";")
    if not header.startswith("data:") or "base64" not in parameters:
        raise APIError(400, f"{name} must be a file, or a base64 data: URL of one")
    try:
        return File("", content_type, decode_base64(encoded))
    except ValueError:
        raise APIError(400, f"the data: URL of {name} is not valid base64") from None


def _suffix(file):
    """That of its name, or else its type's."""
    subtype = file.content_type.partition("/")[2].removeprefix("x-")
    return (
        PurePath(file.name).suffix
        or WAV.get(file.content_type.lower())
        or mimetypes.guess_extension(file.content_type)
        or f".{subtype}"
    )


def _model(name, video, references):
    """The installed model that a request names, or its default."""
    here, noun = models(), "videos" if video else "images"
    if not name:
        model = generate.default_model(references, video, here)
        if model is None:
            given = " from references" if references else ""
            raise APIError(
                404, f"no installed model makes {noun}{given}", "model_not_found"
            )
        return model
    model = generation_models.named(name)
    if model is None:
        raise APIError(404, f"model {name} not found", "model_not_found")
    if model not in here:
        raise APIError(
            404,
            f"model {model.name} is not installed: splash generate installs it with "
            "its first use",
            "model_not_found",
        )
    if model.video != video:
        raise APIError(400, f"{model.name} makes no {noun}")
    return model


def _arguments(job, option, text):
    """The command's arguments, one or none, for a field that holds text."""
    if option == "--adapter":
        return [f"{option}={_adapter(job.adapters, text)}"]
    if option == "--size" and text == "auto":
        return []
    return [f"{option}={text}"]


def _adapter(folder, text):
    """The path of the adapter that text names in the folder, with the strength it
    gives, if any: NAME or NAME=STRENGTH."""
    if folder is None:
        raise APIError(
            400,
            "this server has no adapters: start it with --generation-adapters FOLDER",
        )
    names = sorted(path.name for path in folder.glob("*.safetensors"))
    if not names:
        raise APIError(
            400, "the folder of --generation-adapters holds no .safetensors file"
        )
    if text not in names and text.rpartition("=")[0] not in names:
        raise APIError(
            400, f"adapter must be NAME or NAME=STRENGTH of {', '.join(names)}"
        )
    return folder / text
