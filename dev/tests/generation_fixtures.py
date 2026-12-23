"""What the tests of the image and video models share: the models' names, their files on
the made-up Hub, a tokenizer, pictures, sounds and videos to make something from, and a
server whose generations a made-up engine answers."""

import contextlib
import json
import stat
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers

from dev.tests.server.test_images import psnr
from dev.tests.server_fixtures import HarnessTestCase, openai_client, wait_until
from install import generation_models, paths
from server import generation_jobs, images, references, video_worker
from server.dialects import generation
from server.errors import APIError
from server.generation_jobs import GenerationJobs

VIDEO = "Comfy-Org/MiniMax-H3"
PICTURE = "Comfy-Org/MiniMax-H3-Image"
REFERENCES = "Comfy-Org/MiniMax-H3:Ref2VA"
QWEN = "Comfy-Org/Qwen-Image-2.1:Turbo"
IDEOGRAM = "ideogram-ai/Ideogram-4.6-dev-Comfy"
Z_IMAGE = "Comfy-Org/Z-Image-Turbo"
# The engine itself, where it is built.
BINARY = paths.BINARY
# How loud the tones of a sound are, left and right.
STEREO = (0.5, 0.25)

# `splash generate` with the engine and the installed model beside it.
_COMMAND = """
import contextlib, os, pathlib
from install import assembly, diffusion, models, paths
from server import generate

root = pathlib.Path(__file__).parent
assert os.environ["HF_HUB_OFFLINE"] == "1"
paths.BINARY = root / "engine"
diffusion.prepare = lambda selection, progress, steps: None
assembly.hold = lambda link: (root / "installation", contextlib.nullcontext())
models.leave(generate.main())
"""
# An engine that adds the line of each request to `seen`, waits halfway while there
# is a file `hold`, and ends as the file `behaviour` says.
_ENGINE = """#!{python}
import json, os, pathlib, signal, sys, threading, time
from PIL import Image

root = pathlib.Path(__file__).parent
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT])
header = json.loads(sys.stdin.buffer.readline())
with (root / "seen").open("a") as seen:
    print(json.dumps(header), file=seen)

def drain():
    while os.read(0, 1 << 20):
        pass

threading.Thread(target=drain, daemon=True).start()

def say(**event):
    print(json.dumps(event), flush=True)

say(event="progress", stage="denoise", done=1, total=2)
while (root / "hold").exists():
    if signal.sigpending():
        (root / "stopped").touch()
        sys.exit()
    time.sleep(0.01)
behaviour = (root / "behaviour").read_text()
output = pathlib.Path(header["output"])
if behaviour == "refuses":
    say(event="error", message=f"cannot write {{output.resolve()}}")
    sys.exit(1)
if behaviour == "crashes":
    # As a shell: macOS opens a dialog for a Python that crashes.
    os.execv("/bin/sh", ["sh", "-c", "kill -ABRT $$"])
Image.new("RGB", (header["width"], header["height"])).save(output, "PNG")
say(event="done", output=str(output), seconds=1.5)
"""


def publish(fake, *names):
    """Publish the files of the models named, each a few bytes of its own
    path, in the repositories and at the commits they are named at, and return
    their bytes as the installer's table has them (diffusion._sizes)."""
    sizes = {}
    models = [generation_models.named(name) for name in names]
    for source, file in {
        file for m in models for file in m.with_steps(*m.steps).files.values()
    }:
        path = fake.remote / source.repo / source.revision / file
        path.parent.mkdir(parents=True, exist_ok=True)
        sizes[source, file] = path.write_text(f"{source.repo}/{file}")
    return sizes


def tokenizer_files(directory):
    """A byte-level tokenizer with one token for two ends of a line and a Qwen3
    tokenizer's special tokens at the end of its own, and the configuration
    that names more."""
    newline = "\u010a"  # as a byte-level vocabulary spells it
    vocabulary = [*sorted(pre_tokenizers.ByteLevel.alphabet()), newline * 2]
    tokenizer = Tokenizer(
        models.BPE({c: i for i, c in enumerate(vocabulary)}, [(newline, newline)])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    special = ["<|im_start|>", "<|im_end|>"]
    special += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
    tokenizer.add_special_tokens(special)
    directory.mkdir()
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"additional_special_tokens": [*special, "<d>", "</d>"]})
    )
    return tokenizer


def png(path, size, color=(255, 0, 0)):
    Image.new("RGB", size, color).save(path)
    return path


def sips(path, copy):
    """The picture at path as a HEIC, which macOS writes."""
    command = ["/usr/bin/sips", "-s", "format", "heic", str(path), "--out", str(copy)]
    subprocess.run(command, check=True, capture_output=True)
    return copy


def heic(path, size):
    """A picture red above and blue below as an iPhone writes one: stored
    turned, its top on the left, with the tag that turns it upright."""
    width, height = size
    image = Image.new("RGB", (height, width), (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, height // 2, width))
    turned = Image.Exif()
    turned[0x0112] = 6
    jpeg = path.with_suffix(".jpg")
    image.save(jpeg, exif=turned, quality=95)
    return sips(jpeg, path)


def large_photo(path):
    """A JPEG of 20 megapixels, of coloured squares of 6 pixels."""
    squares = np.random.default_rng(0).integers(0, 256, (700, 800, 3), np.uint8)
    large = Image.fromarray(squares).resize((4800, 4200), Image.Resampling.NEAREST)
    large.save(path, "JPEG", quality=90)
    return path


def likeness_reduced(read):
    """How close, in dB, the pixels read gives of large_photo are to themselves
    where a JPEG of so many pixels decodes at a reduced size, as a phone's of 48
    megapixels does."""
    whole = read()
    with mock.patch.object(images, "MAX_SOURCE_PIXELS", 8_000_000):
        return psnr(whole, read())


def write_wav(path, seconds, tones, rate=48_000):
    """A sound with a tone as loud as each of tones on a channel of its own."""
    times = np.arange(round(seconds * rate)) / rate
    samples = np.sin(2 * np.pi * 440 * times)[:, None] * tones
    with wave.open(str(path), "wb") as file:
        file.setnchannels(len(tones))
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes((samples * 32767).astype("<i2").tobytes())
    return path


def frame_times(count, fps, seconds):
    """When each of so many frames at a constant rate is shown and the last one
    ends, as the engine tells those before so many seconds."""
    return [time for i in range(count + 1) if (time := i / fps) < seconds]


@contextlib.contextmanager
def stand_in_video(videos, size=(64, 36)):
    """In place of the engine's decoder, one for which the paths in videos hold
    so many frames at so many a second, each frame of a grey of its index, and
    no sound where the file is empty. The engine itself reads every other sound,
    whatever stands in for it elsewhere."""
    read_sound = references._read_sound

    def sound(path, count, **options):
        if path in videos and not path.stat().st_size:
            return 0, b""
        with mock.patch.object(references.paths, "BINARY", BINARY):
            return read_sound(path, count, **options)

    def file_frames(binary, path, seconds, choose, take):
        if path not in videos:
            raise APIError(400, "video could not be decoded: it holds no video track")
        indices = choose(*videos[path], frame_times(*videos[path], seconds))
        for position, index in enumerate(indices):
            rgb = bytearray([index % 256]) * (size[0] * size[1] * 3)
            take(position, size[1], size[0], rgb)
        return indices

    with (
        mock.patch.object(video_worker, "file_frames", file_frames),
        mock.patch.object(references, "_read_sound", sound),
    ):
        yield


class GenerationTestCase(HarnessTestCase):
    """A server with stand-ins for the engine and what is installed."""

    installed = {PICTURE, QWEN, VIDEO, REFERENCES}
    # The numbers of steps that these lack something for.
    lacking = ()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        (self.root / "command.py").write_text(_COMMAND)
        engine = self.root / "engine"
        engine.write_text(_ENGINE.format(python=sys.executable))
        engine.chmod(engine.stat().st_mode | stat.S_IXUSR)
        (self.root / "installation").mkdir()
        tokenizer_files(self.root / "installation/tokenizer")
        (self.root / "behaviour").write_text("answers")
        self.adapters = self.root / "adapters"
        self.adapters.mkdir()
        (self.root / "secret.safetensors").touch()
        self.room = mock.Mock(side_effect=APIError(503, "busy", "engine_busy"))

        def installed(selection, steps=None):
            return selection.model in self.installed and steps not in self.lacking

        command = (sys.executable, "-P", str(self.root / "command.py"))
        for patch in (
            mock.patch.object(generation_jobs, "COMMAND", command),
            mock.patch.object(generation.diffusion, "installed", installed),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.server = self.harness(timeout=60)
        self.jobs = GenerationJobs(self.room, self.adapters)
        self.addCleanup(self.jobs.close)
        self.server.server.generation_jobs = self.jobs
        self.client = openai_client(self.server).with_options(timeout=60)

    def seen(self):
        """The lines of the engine's requests."""
        seen = self.root / "seen"
        return (
            [*map(json.loads, seen.read_text().splitlines())] if seen.exists() else []
        )

    def until(self, reached):
        """What reached() is, once it is something: a program may have to start first."""
        return wait_until(reached, timeout=30)

    def ended(self, video):
        """A video once its job has ended."""
        return self.until(
            lambda: (now := self.client.videos.retrieve(video.id)).completed_at and now
        )

    def hold(self):
        """Have the engine wait halfway until `go`, and be there for a stop."""
        (self.root / "hold").touch()
        self.addCleanup(self.go)

    def go(self):
        (self.root / "hold").unlink(missing_ok=True)

    def files(self):
        """What the jobs' folder holds, but for the folders."""
        root = Path(self.jobs._root.name)
        return sorted(p.name for p in root.glob("*/*") if p.name != "log")

    def post(self, path, **body):
        status, _, payload = self.server.request("POST", path, body)
        return status, json.loads(payload)

    def refusal(self, path, **body):
        """The status and the message a request is refused with."""
        status, answer = self.post(path, **{"prompt": "a cat", **body})
        self.assertIn("error", answer)
        return status, answer["error"]["message"]
