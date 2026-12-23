"""A prompt written out in full by the chat model that Splash runs, as MiniMax's and Ideogram's
models expect it. That is `splash generate --rewrite`, whose texts and rules these are: the
command is run beside the engine that the other nodes have.
"""

import json
import os
import subprocess
import tempfile

import comfy.model_management
from PIL import Image

from . import engine

# By what the node calls them.
MODELS = {
    "MiniMax-H3 video": "Comfy-Org/MiniMax-H3",
    "MiniMax-H3 video from references": "Comfy-Org/MiniMax-H3:Ref2VA",
    "MiniMax-H3-Image": "Comfy-Org/MiniMax-H3-Image",
    "Ideogram 4.6": "ideogram-ai/Ideogram-4.6-dev-Comfy",
}


def write_out(prompt, model, size, seconds, frames, images, port):
    """The prompt in full, and the shape that a picture's is written for, as 3:2. `frames`: a
    video's first and last by their options, `images`: what it is made from."""
    options = ["--model", MODELS[model], "--port", str(port)]
    if all(size):
        options += ["--size", "{}x{}".format(*size)]
    if "video" in model:
        options += ["--seconds", f"{seconds:g}"]
    with tempfile.TemporaryDirectory(prefix="splash-prompt-") as folder:
        given = [*frames.items(), *(("--reference", image) for image in images)]
        for number, (option, image) in enumerate(given):
            if image is not None:
                file = os.path.join(folder, f"{number}.png")
                values = image[0, ..., :3].mul(255).round().clamp(0, 255).byte()
                Image.fromarray(values.cpu().numpy()).save(file, compress_level=1)
                options += [option, file]
        launcher = engine.script("launcher.py") or [engine.program()]
        command = [*launcher, "generate", "--json", "--rewrite", *options]
        return _written([*command, "--", prompt])


def _written(command):
    # A model that is not installed is refused, and not downloaded by surprise.
    program = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ | {"HF_HUB_OFFLINE": "1"},
    )
    try:
        while True:
            try:
                said, error = program.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                comfy.model_management.throw_exception_if_processing_interrupted()
    except BaseException:
        program.terminate()
        program.communicate()
        raise
    for line in said.splitlines():
        event = json.loads(line)
        if event["event"] == "rewritten":
            return event["prompt"], event["ratio"] or ""
        if event["event"] == "error":
            raise engine.EngineError(event["message"])
    lines = error.strip().splitlines() or ["Splash ended without a word"]
    raise engine.EngineError(lines[-1].partition("error: ")[2] or lines[-1])
