"""A prompt written out by a chat model, as MiniMax-H3 or Ideogram expects it.

MiniMax trained its models on long, structured prompts. An installation holds
in rewriting/ what it publishes to write them (install/generation_models.py): for
pictures the requests of its prompt expander, MiniMax-H3-Image-PE, for videos
its guides. Ideogram trained its own on captions in JSON, and wrote two requests
for them that any chat model can answer, which are a part of Splash
(ideogram-prompts/). Here the chat model a running `splash serve` serves,
whichever it is, answers with the prompt. It is shown the pictures that go with
it.
"""

import base64
import contextlib
import io
import json
import math
import re
from pathlib import Path

from install.models import ModelError

from . import loopback

# The most tokens of an answer, its reasoning among them. The expander's own
# limit, 4,096, is close for a chat model, which may reason for longer:
# Qwen3.6-35B-A3B took 3,342 for one short prompt.
MAX_TOKENS = 16_384
# A picture's shape, such as "3:2".
RATIO = "^[1-9][0-9]{0,4}:[1-9][0-9]{0,4}$"
# The answer the expander's prompt for an edit asks for: a schema is published
# for the other prompt alone.
EDIT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "expanded_caption_and_target_aspect_ratio",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "expanded_caption": {"type": "string"},
                "target_aspect_ratio": {"type": "string", "pattern": RATIO},
            },
            "required": ["expanded_caption", "target_aspect_ratio"],
            "additionalProperties": False,
        },
    },
}


def _object(optional=(), **properties):
    return {
        "type": "object",
        "properties": properties,
        "required": [name for name in properties if name not in optional],
        "additionalProperties": False,
    }


def _array(items):
    return {"type": "array", "items": items}


# Ideogram's requests, the keys of whose answers come in this order, as its model
# was trained on them. The boxes by which the request for a picture has the chat
# model lay out what needs a place are no part of the caption.
IDEOGRAM_PROMPTS = Path(__file__).parent / "ideogram-prompts"
_STRING = {"type": "string"}
_RATIO = {**_STRING, "pattern": RATIO}
_BOX = {**_array({"type": "integer"}), "minItems": 4, "maxItems": 4}
_BOXED = ("bbox",)  # what an element may leave out
_ENTRIES = _array(_object(type=_STRING, desc=_STRING))
CAPTION = _object(
    aspect_ratio=_RATIO,
    high_level_description=_STRING,
    compositional_deconstruction=_object(
        background=_STRING,
        elements=_array(
            {
                "anyOf": [
                    _object(_BOXED, type={"const": "obj"}, bbox=_BOX, desc=_STRING),
                    _object(
                        _BOXED,
                        type={"const": "text"},
                        bbox=_BOX,
                        text=_STRING,
                        desc=_STRING,
                    ),
                ]
            }
        ),
    ),
)
INSTRUCTION = _object(
    target_canvas=_object(aspect_ratio=_RATIO),
    instruction_caption=_object(
        high_level_instruction=_STRING,
        content_change_instructions=_ENTRIES,
        content_that_stay_the_same=_ENTRIES,
        style_change_instructions=_ENTRIES,
        style_that_stay_the_same=_ENTRIES,
    ),
)
# What the guide leaves to its reader, by the rules MiniMax's own skill adds.
FOLLOW = (
    "Rewrite the user's request into the final prompt of one video, as the guide "
    "below says. Write it in English, but keep dialogue, lyrics and on-screen text "
    "in their own language. Describe what is seen and heard, shot by shot, instead "
    "of summing up a plot. The shots together last exactly as long as the video. "
    "Where its first or last frame is given, say how the timeline starts from it "
    "or arrives at it. Answer with the final prompt alone.\n\n"
)
# What the guide for references leaves to its reader.
REFER = (
    "\n\nThis video is made from references: the guide below, which builds on the one "
    "above, gives the form of its prompt. Call each reference by the label it comes "
    "with. You are shown the pictures alone. Of a video or a sound you know how long "
    "it lasts and what the request says of it: do not make up what else is in it, but "
    "let its label stand for that.\n\n"
)
# The guide's name for a video's task, by the frames it is given.
TASKS = {
    (): "T2VA",
    ("first",): "I2VA",
    ("first", "last"): "FL2VA",
    ("last",): "L2VA",
}


def check_server(port, pictures):
    """Raise the ModelError of a port where no Splash server answers, of one
    that refuses the key, or, where there are `pictures` to show, of a chat model
    that reads none: within seconds, as another program might never answer what
    the chat model is asked."""
    with _telling(port):
        model = loopback.request_json(port, "/v1/models", timeout=2)["data"][0]
        if model["owned_by"] != "splash":
            raise LookupError("another program's")
        name, reads = model["id"], model["input_modalities"]
    if pictures and "image" not in reads:
        raise ModelError(
            f"the chat model {name} reads no images, and the prompt is to be written "
            "for those given: serve one that does"
        )


def picture(port, texts, prompt):
    """prompt for a picture, and the shape it is written for, such as "3:2".
    texts is an installation's rewriting/, port the server's."""
    body = json.loads(_read(texts, "request_params.json"))
    body["messages"] = [
        {"role": "system", "content": _read(texts, "system_prompt.txt").rstrip("\n")},
        {"role": "user", "content": _read(texts, "task_prompt.txt").format(prompt)},
    ]
    return _ask(port, body, _caption("aspect_ratio"))


def edit(port, texts, prompt, given, size):
    """prompt for a picture made of those `given`, and the shape it is written
    for: that of size, or where it is None the one the chat model finds. The
    message has the parts that MiniMax's prompt for an edit names."""
    count = len(given)
    content = [
        _text(_read(texts, "edit_prompt.txt")),
        _text(
            f"Reference Image Count:\n{count} input image(s), labeled <Picture 1> "
            f"through <Picture {count}>."
        ),
    ]
    for reference in given:
        label = f"{reference.labels[0]} [aspect_ratio {_ratio(reference.size)}]"
        content += [_text(f"Reference Media:\n- {label}"), _jpeg(reference.picture)]
    content.append(
        _text(
            "\nUser Editing Instruction (JSON string):\n"
            f"{json.dumps(prompt, ensure_ascii=False)}\n\n"
            "User Aspect Ratio Selection:\n"
            f"{_ratio(size) if size else 'adaptive'}\n\n"
            "Apply the instructions above to the supplied inputs and reference images. "
            "Output only the required two-field JSON object."
        )
    )
    body = json.loads(_read(texts, "request_params.json"))
    body["response_format"] = EDIT_FORMAT
    body["messages"] = [{"role": "user", "content": content}]
    return _ask(port, body, _caption("target_aspect_ratio"))


def caption(port, prompt, given, size):
    """prompt as Ideogram's caption in JSON of a picture, or of an edit of those
    `given`, and the shape it is written for: that of size, or where it is None the
    one the chat model finds."""
    if given:
        request, _ = _sections("image_to_image_v1.txt")
        ratios = "\n".join(
            f"  {reference.labels[0]}: {_ratio(reference.size)}" for reference in given
        )
        text = f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}"
        content = [*(_jpeg(reference.picture) for reference in given), _text(text)]
        schema = INSTRUCTION
    else:
        request, content = _sections("text_to_image_v1.txt")
        ratio = _ratio(size) if size else "auto"
        content = content.replace("{{aspect_ratio}}", ratio)
        content = content.replace("{{original_prompt}}", prompt)
        schema = CAPTION

    def read(answer):
        fields = json.loads(answer)
        ratio = fields.pop("aspect_ratio", None)
        if given:
            ratio = fields.pop("target_canvas")["aspect_ratio"]
        else:
            for element in fields["compositional_deconstruction"]["elements"]:
                element.pop("bbox", None)
        written = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
        return written, _ratio(size) if size else ratio

    body = {
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "caption", "strict": True, "schema": schema},
        },
        "messages": [
            {"role": "system", "content": request},
            {"role": "user", "content": content},
        ],
    }
    return _ask(port, body, read)


def _sections(name):
    """The system's part of one of Ideogram's requests, and the user's, if it has
    one, each after its name in brackets on a line of its own."""
    text = _read(IDEOGRAM_PROMPTS, name)
    parts = re.split(r"^\[(META|SYSTEM|USER)\]$", text, flags=re.MULTILINE)
    named = dict(zip(parts[1::2], parts[2::2], strict=True))
    return named["SYSTEM"].strip(), named.get("USER", "").strip()


def video(port, texts, prompt, size, seconds, keyframes, given):
    """prompt for a video of this size and length. keyframes are its first
    and last frame, or either: the frame's number, and the picture. given are the
    references it is made from in their place."""
    frames = [("last", seconds) if frame else ("first", 0) for frame, _ in keyframes]
    task = "Ref2VA" if given else TASKS[tuple(name for name, _ in frames)]
    guide = FOLLOW + _read(texts, "guide.md")
    if given:
        guide += REFER + _read(texts, "references.md")
    content = [
        _text(
            f"Task: {task}\n"
            f"Duration: {seconds:.2f} seconds\n"
            f"Size: {size[0]}x{size[1]}\n"
            f"Request: {prompt}"
        )
    ]
    for number, ((name, time), (_, picture)) in enumerate(zip(frames, keyframes), 1):
        label = f"<Picture {number}>, the {name} frame, at {time:.2f} seconds:"
        content += [_text(f"\n{label}\n"), _jpeg(picture)]
    for reference in given:
        content += _told(reference)
    body = {
        "reasoning_effort": "xhigh",
        "messages": [
            {"role": "system", "content": guide},
            {"role": "user", "content": content},
        ],
    }
    return _ask(port, body, str.strip)


def _read(texts, name):
    return (texts / name).read_text(encoding="utf-8")


def _text(text):
    return {"type": "text", "text": text}


def _jpeg(picture):
    """A picture, in less than half the bytes of a PNG: as those, nine photos for
    a large video come to 125 of the 128 MB the server takes a request of."""
    from PIL import Image

    jpeg = io.BytesIO()
    size = picture.width, picture.height
    Image.frombytes("RGB", size, picture.pixels[0]).save(jpeg, "JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def _told(reference):
    """What the chat model gets of a video's reference: a picture itself, and of
    a video or a sound its kind and its length."""
    label, *sound = reference.labels
    if reference.picture:
        return [_text(f"\n{label}:\n"), _jpeg(reference.picture)]
    kind = "video" if reference.frames.pixels else "sound"
    told = f"a {kind} of {reference.seconds:.2f} seconds"
    told += "".join(f", with the sound {audio}" for audio in sound)
    return [_text(f"\n{label}, {told}\n")]


def _caption(ratio):
    """What reads the expander's answer, which has the shape under this key."""

    def read(answer):
        fields = json.loads(answer)
        return fields["expanded_caption"].strip(), fields[ratio]

    return read


def _ratio(size):
    """A size's shape in the lowest terms, such as "3:2"."""
    divisor = math.gcd(*size)
    return ":".join(str(side // divisor) for side in size)


@contextlib.contextmanager
def _telling(port):
    """Has a ModelError tell a refusal of the server on this port, and an
    answer that is not Splash's."""
    try:
        yield
    except loopback.Refusal as refusal:
        raise ModelError(str(refusal)) from None
    except (LookupError, TypeError, ValueError):
        # None, or another program's: Splash holds an answer to its schema.
        raise ModelError(
            f"no Splash server answers on port {port}: start a chat model with "
            "splash serve first"
        ) from None


def _ask(port, body, read):
    """What read makes of the chat model's whole answer to body."""
    body["max_tokens"] = MAX_TOKENS
    with _telling(port):
        answer = loopback.request_json(port, "/v1/chat/completions", body)
        choice = answer["choices"][0]
        content = choice["message"]["content"]
        if choice["finish_reason"] == "stop" and content:
            return read(content)
    raise ModelError("the chat model stopped before it had written the prompt")
