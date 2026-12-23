"""The files of `splash generate --reference`, read into what the engine's
request holds of them (runtime/diffusion/Request.hpp).

A model has a reference twice, each copy of the size its makers give it: the
text encoder reads one ahead of the prompt, after the label the prompt calls it
by, and the denoiser has the other beside what it makes. Of a sound the text
encoder reads the label alone. MiniMax's video model takes pictures, videos and
sounds, and the picture models pictures, which they edit. Ideogram's text encoder
reads the prompt alone.
"""

import itertools
import math
import subprocess
import tempfile
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from install import paths
from install.models import ModelError

from . import images, video_worker
from .errors import APIError

FRAMES_PER_SECOND = 24
SAMPLES_PER_SECOND = 32_000
# The side in pixels of what a row of the denoiser stands for, and a picture
# token of the text encoder: a size holds whole ones.
SIDE = 32
# The longest side the engine takes (runtime/diffusion/Command.mm).
MAX_SIDE = 16384
# The longer side of a picture or video over its shorter one, at most.
MAX_ASPECT = 4
# The longest video the model makes, and the longest video or sound it takes, or
# all its videos together, or all its sounds.
MAX_SECONDS = 15
MIN_SECONDS = 2
# What a video the model made of so many seconds lasts, to a tenth: 362 frames.
MADE_SECONDS = 15.1
# The most files the video model takes, and of each kind; a video's own sound
# is not one.
MAX_FILES = 12
MAX_OF_KIND = {"image": 9, "video": 3, "sound": 3}
# The most pictures MiniMax's picture model takes, the shorter side its text
# encoder reads one at, and the bounds of the one its denoiser has it at.
MINIMAX_PICTURES = 16
TEXT_SIDE = 1024
LATENT_SIDES = (1024, 2048)
# The most pictures Qwen-Image-2.1 takes, and the side of the square of as many
# pixels as both its encoders have one in.
QWEN_PICTURES = 10
QWEN_SIDE = 1024
# The sides of the pictures that Ideogram 4.6 makes and takes, how many times the
# other one may be, the most pixels of one, and the most squares of SIDE x SIDE of
# all it takes together. A chat model that writes its prompt is shown one with a
# longer side of at most IDEOGRAM_SHOWN.
IDEOGRAM_SIDES = (256, 8192)
IDEOGRAM_ASPECT = 6
IDEOGRAM_PIXELS = 4096 * 4096
IDEOGRAM_SQUARES = 20_480
IDEOGRAM_SHOWN = 1024
# Of a video the text encoder reads every 12th frame, two a second, and at most
# this many pixels in all.
FRAMES_PER_SAMPLE = 12
MAX_SAMPLED_PIXELS = 25_165_824
# The frames of a video that are resized at once, while the next is decoded.
RESIZING = 4


class Tier(NamedTuple):
    """How large the video model takes references for an output whose shorter
    side is at most `side`: a video in its own shape with a shorter side of
    `side` and at most `pixels`, a picture with one of `picture_side`."""

    side: int
    pixels: int
    picture_side: int


# Pika's, up to the largest video its model makes; one nearer a square may have
# a shorter side above the last, and takes that tier too.
TIERS = (
    Tier(480, 832 * 480, 1024),
    Tier(544, 960 * 544, 1024),
    Tier(768, 1344 * 768, 2048),
)


@dataclass(frozen=True)
class Frames:
    """Frames of one size, a picture's one or a video's; none of a sound."""

    width: int = 0
    height: int = 0
    pixels: tuple[bytes, ...] = ()
    # The bytes of a pixel: 3 of an RGB one, 4 of an RGBA one.
    channels: int = 3

    @classmethod
    def of(cls, image):
        return cls(*image.size, (image.tobytes(),), len(image.getbands()))

    def listed(self):
        """As a request's line lists them."""
        return {
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "frames": len(self.pixels),
        }


@dataclass(frozen=True)
class Reference:
    path: Path
    # What the prompt calls it: "<Picture 1>", of Qwen-Image-2.1 "<image1>", of
    # Ideogram "image 1", or "<Video 1>" and, of its sound, "<Audio 1>".
    labels: tuple[str, ...]
    # What the text encoder reads of it, in this order: texts and Frames.
    shown: tuple[str | Frames, ...]
    # What the denoiser has: its frames, and its sound, left and right in turn
    # in fp32.
    frames: Frames
    sound: bytes = b""
    # The own width and height of a picture to edit, whose shape the edit takes
    # unless a size is given.
    size: tuple[int, int] = (0, 0)
    # Of a picture that the text encoder does not read, the copy a chat model is
    # shown, and the picture as it was given.
    seen: Frames | None = None
    whole: Frames | None = None

    @property
    def picture(self):
        """The copy a chat model is shown of a picture, that the text encoder reads
        if it does; None of a video or a sound."""
        if self.seen or len(self.frames.pixels) != 1:
            return self.seen
        return self.shown[-1]

    @property
    def seconds(self):
        """How long the denoiser's copy of a video or a sound lasts."""
        if frames := len(self.frames.pixels):
            return frames / FRAMES_PER_SECOND
        return len(self.sound) / 8 / SAMPLES_PER_SECOND


class _Tally:
    """The files the video model is given so far: holds them to its limits, and
    numbers the labels of each kind."""

    def __init__(self):
        self.files, self.seconds, self.labels = Counter(), Counter(), Counter()

    def add(self, path, kind, seconds=None):
        """Count one more file of a kind, and how long it lasts, if not a picture."""
        self.files[kind] += 1
        if self.files[kind] > MAX_OF_KIND[kind]:
            raise ModelError(
                f"{path} is one {kind} too many: the model takes {MAX_OF_KIND[kind]}, "
                "so leave one out"
            )
        if seconds is None:
            return
        # As the message gives it: an MP3 of 15 seconds decodes to 15.03.
        if not MIN_SECONDS <= round(seconds, 1) <= MADE_SECONDS:
            raise ModelError(
                f"{path} lasts {seconds:.1f} seconds: a {kind} must last from "
                f"{MIN_SECONDS} to {MAX_SECONDS}, so cut it or give a longer one"
            )
        self.seconds[kind] += seconds
        if round(self.seconds[kind], 1) > MADE_SECONDS:
            raise ModelError(
                f"with {path} the {kind}s last {self.seconds[kind]:.1f} seconds: "
                f"together they may last {MAX_SECONDS}, so cut one or leave it out"
            )

    def label(self, kind):
        self.labels[kind] += 1
        return f"<{kind} {self.labels[kind]}>"


def for_video(files, size, length):
    """Yields the video model's references for a video of this size and so many
    frames, to which a longer one is cut, each once it is read."""
    _check_count(files, MAX_FILES)
    tier = next((tier for tier in TIERS if tier.side >= min(size)), TIERS[-1])
    samples = round(length / FRAMES_PER_SECOND * SAMPLES_PER_SECOND)
    tally = _Tally()

    def read(path):
        if video := _read_video(path, tier, length, tally):
            try:
                _, sound = _read_sound(path, samples)
            except ModelError as error:
                raise ModelError(
                    f"the sound of {path} cannot be read: {error}; the file may be "
                    "damaged or incomplete, or its sound need converting to AAC"
                ) from None
            # The sound's label comes first, as its rows do in the denoiser.
            audio = [tally.label("Audio")] if sound else []
            name = tally.label("Video")
            texts = [f"{label}: " for label in (*audio, name)]
            whole = (len(video.pixels) - 5) // 17 * 17 + 5
            frames = Frames(video.width, video.height, video.pixels[:whole])
            shown = (*texts, *_sampled(video))
            return Reference(path, (name, *audio), shown, frames, sound)
        if picture := read_picture(path, tier.picture_side):
            tally.add(path, "image")
            _check_shape(path, picture.size)
            picture = images.over_white(picture)
            copy = Frames.of(_with_side(picture, tier.picture_side))
            name = tally.label("Picture")
            return Reference(path, (name,), (f"{name}: ", copy), copy)
        try:
            seconds, sound = _read_sound(path, samples, counted=True)
        except ModelError:
            seconds = 0
        if not seconds:
            raise ModelError(
                f"{path} is no image, video or sound that macOS reads: it may be "
                "damaged or incomplete, or need converting to a PNG, MP4 or M4A file"
            )
        tally.add(path, "sound", seconds)
        name = tally.label("Audio")
        return Reference(path, (name,), (f"{name}: ",), Frames(), sound)

    yield from map(read, files)
    if files and tally.files["sound"] == len(files):
        raise ModelError(
            f"{files[0]} is a sound: the model takes one beside an image or a "
            "video, so give one of those too"
        )


def for_minimax_picture(files):
    """Yields the pictures MiniMax's picture model edits, each once it is read.
    The text encoder reads "Picture 1: " before the one the prompt calls
    <Picture 1>."""
    low, high = LATENT_SIDES
    for number, path, picture in _pictures(files, MINIMAX_PICTURES, high):
        _check_shape(path, picture.size)
        picture = images.over_white(picture)
        shorter = min(picture.size)
        if low <= shorter <= high:
            # Its own pixels, but for those past its last whole row and column.
            width, height = (side // SIDE * SIDE for side in picture.size)
            latent = picture.crop((0, 0, width, height))
        else:
            latent = _with_side(picture, low if shorter < low else high)
        shown = (f"Picture {number}: ", Frames.of(_with_side(picture, TEXT_SIDE)))
        labels = (f"<Picture {number}>",)
        frames = Frames.of(latent)
        yield Reference(path, labels, shown, frames, size=picture.size)


def for_qwen_picture(files):
    """Yields the pictures Qwen-Image-2.1 edits, each once it is read. Both its
    encoders have one at the same size: the denoiser with its transparency, and
    the text encoder over white, which it is put on once it is resized."""
    from PIL import Image

    for number, path, picture in _pictures(files, QWEN_PICTURES, QWEN_SIDE):
        size = size_in_shape(picture.size, QWEN_SIDE**2)
        if max(size) > MAX_SIDE:
            width, height = picture.size
            raise ModelError(
                f"{path} is {width}x{height}, too long for the model: crop it"
            )
        copy = picture.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        label = f"<image{number}>"
        # A space parts it from the picture before it.
        text = label if number == 1 else f" {label}"
        shown = (text, Frames.of(images.over_white(copy)))
        yield Reference(path, (label,), shown, Frames.of(copy), size=picture.size)


def for_ideogram_picture(files):
    """Yields the pictures Ideogram 4.6 edits, each once it is read, its sides cut to
    whole SIDEs by scaling it."""
    from PIL import Image

    least, greatest = IDEOGRAM_SIDES
    squares = 0
    for number, path, picture in _pictures(files, len(files), greatest):
        picture = images.over_white(picture)
        scale = min(1, math.sqrt(IDEOGRAM_PIXELS / math.prod(picture.size)))
        size = tuple(int(side * scale) // SIDE * SIDE for side in picture.size)
        if (
            min(size) < least
            or max(size) > greatest
            or max(size) > IDEOGRAM_ASPECT * min(size)
        ):
            width, height = picture.size
            raise ModelError(
                f"{path} is {width}x{height}: Ideogram takes images with sides from "
                f"{least} to {greatest} pixels, one at most {IDEOGRAM_ASPECT} times the "
                "other, so crop it or give a larger one"
            )
        squares += math.prod(size) // SIDE**2
        if squares > IDEOGRAM_SQUARES:
            raise ModelError(
                f"with {path} the images have more than the "
                f"{IDEOGRAM_SQUARES * SIDE**2:,} pixels that Ideogram takes together: "
                "leave one out or give smaller ones"
            )
        copy = picture
        if size != picture.size:
            copy = picture.resize(size, Image.Resampling.BICUBIC)
        seen = picture.copy()
        seen.thumbnail((IDEOGRAM_SHOWN, IDEOGRAM_SHOWN))
        yield Reference(
            path,
            (f"image {number}",),
            (),
            Frames.of(copy),
            size=picture.size,
            seen=Frames.of(seen),
            whole=Frames.of(picture),
        )


def _pictures(files, most, side):
    """Yields the number of each of at most so many pictures, its path, and
    the picture as read_picture gives it."""
    _check_count(files, most)
    for number, path in enumerate(files, 1):
        picture = read_picture(path, side)
        if picture is None:
            raise ModelError(not_a_picture(path))
        yield number, path, picture


def size_in_shape(shape, area):
    """The size of about `area` pixels in the shape of this one."""
    return _whole(shape, math.sqrt(area / math.prod(shape)))


def read_picture(path, side):
    """The picture at path as images.upright gives it; None of a file that
    holds none macOS reads."""
    from PIL import Image, UnidentifiedImageError

    try:
        try:
            with warnings.catch_warnings():
                # images holds a picture to fewer pixels than Pillow warns of.
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                return images.upright(path.read_bytes(), side)
        except images.ImageError as error:
            if not isinstance(error.__cause__, UnidentifiedImageError):
                raise
        # Of a format Pillow does not know, as an iPhone's HEIC, macOS makes a
        # JPEG, which may be twice as large as a PNG, or, of one that may be
        # transparent, a PNG: its JPEG of a transparent HEIC is over black.
        command = ["/usr/bin/sips", "-g", "hasAlpha", str(path)]
        told = subprocess.run(command, capture_output=True).stdout
        kind = "png" if told.endswith(b"hasAlpha: yes\n") else "jpeg"
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / f"picture.{kind}"
            options = ["-s", "format", kind, "-s", "formatOptions", "best"]
            command = ["/usr/bin/sips", *options, str(path), "--out", str(copy)]
            failed = subprocess.run(command, capture_output=True).returncode
            # Of an empty file it makes none and reports success.
            if failed or not copy.is_file():
                return None
            return images.upright(copy.read_bytes(), side)
    except images.ImageError as error:
        too_large = isinstance(error.__cause__, Image.DecompressionBombError)
        if str(error) == images.UNPROCESSABLE and not too_large:
            raise ModelError(
                f"{path} cannot be read: it may be damaged or incomplete"
            ) from None
        raise ModelError(
            f"{path}: {error}; save it as a PNG or JPEG file of at most 32 megapixels"
        ) from None


def not_a_picture(path):
    return (
        f"{path} is no image that macOS reads: it may be damaged or incomplete, or "
        "need converting to a PNG or JPEG file"
    )


def _check_count(files, most):
    if len(files) > most:
        raise ModelError(
            f"{len(files)} references are given: the model takes {most}, so leave "
            "some out"
        )


def _check_shape(path, size):
    if min(size) < SIDE or max(size) > MAX_ASPECT * min(size):
        raise ModelError(
            f"{path} is {size[0]}x{size[1]}: a side must be at least {SIDE} pixels and "
            f"at most {MAX_ASPECT} times the other, so crop it or give a larger one"
        )


def _whole(size, scale):
    """Each side scaled, to the nearest multiple of SIDE."""
    return tuple(max(SIDE, round(side * scale / SIDE) * SIDE) for side in size)


def _with_side(picture, side):
    """A picture in its own shape with a shorter side of `side`."""
    from PIL import Image

    size = _whole(picture.size, side / min(picture.size))
    return picture.resize(size, Image.Resampling.LANCZOS)


def _video_size(size, tier):
    """The size the video model takes a video of this size at."""
    aspect = size[0] / size[1]
    whole = (tier.side * max(aspect, 1), tier.side / min(aspect, 1))
    return _whole(whole, min(1, math.sqrt(tier.pixels / math.prod(whole))))


def _at_rate(times, count, length):
    """The frame a video of so many shows at each of its first `length` 24ths of a
    second. times are when each is shown and when the last ends, before that. One
    starts at the nearest 24th and stays until the next, the first from the
    video's start."""

    def tick(time):
        return math.floor(round(time * FRAMES_PER_SECOND, 6) + 0.5)

    starts = [0, *map(tick, times[1:]), length]
    return [
        frame
        for frame, (start, end) in enumerate(itertools.pairwise(starts[: count + 1]))
        for _ in range(start, min(end, length))
    ]


def _read_video(path, tier, length, tally):
    """The first `length` frames at 24 a second of the video at path, which it
    adds to the tally; None of a file that holds none macOS reads."""
    from PIL import Image

    shown, taken = [], []
    size = None
    threads = ThreadPoolExecutor(RESIZING)

    def resized(size, *decoded):
        frame = Image.frombuffer("RGB", *decoded, "raw", "RGB", 0, 1)
        return frame.resize(size, Image.Resampling.LANCZOS).tobytes()

    def choose(total, fps, times):
        tally.add(path, "video", total / fps)
        shown.extend(_at_rate(times, total, length))
        return sorted(set(shown))

    def take(position, height, width, rgb):
        nonlocal size
        if size is None:
            _check_shape(path, (width, height))
            size = _video_size((width, height), tier)
        # No more of the video's own frames are held, each of up to 106 MB.
        if len(taken) >= RESIZING:
            taken[-RESIZING].result()
        taken.append(threads.submit(resized, size, (width, height), rgb))

    try:
        with threads:
            seconds = math.ceil(length / FRAMES_PER_SECOND)
            indices = video_worker.file_frames(
                paths.BINARY, path, seconds, choose, take
            )
    except APIError as error:
        # The decoder found no video in it before it asked for frames.
        if error.status == 400 and not shown:
            return None
        reason = error.message.removeprefix("video could not be decoded: ")
        if reason != error.message:
            reason += (
                "; it may be damaged or incomplete, or need converting to an H.264 "
                "or HEVC file"
            )
        raise ModelError(f"{path}: {reason}") from None
    rgb = dict(zip(indices, (each.result() for each in taken), strict=True))
    return Frames(*size, tuple(rgb[index] for index in shown))


def _sampled(video):
    """What the text encoder reads of a video: its samples in pairs, the last
    twice where one is over, each after the mean of its frames' times."""
    from PIL import Image

    samples = list(enumerate(video.pixels))[::FRAMES_PER_SAMPLE]
    samples += samples[-1:] * (len(samples) % 2)
    pixels = min(MAX_SAMPLED_PIXELS / len(samples), images.MAX_PIXELS)
    height, width = images.smart_resize(video.height, video.width, pixels)

    def copy(rgb):
        frame = Image.frombytes("RGB", (video.width, video.height), rgb)
        return frame.resize((width, height), Image.Resampling.BICUBIC).tobytes()

    for (start, first), (end, second) in zip(samples[::2], samples[1::2]):
        yield f"<{(start + end) / 2 / FRAMES_PER_SECOND:.1f} seconds>"
        yield Frames(width, height, (copy(first), copy(second)))


def _read_sound(path, count, counted=False):
    """How many seconds the sound of the file at path lasts, silent where it has
    not begun, and its first `count` samples at 32 kHz as a Reference has them, a
    mono one's on both sides; 0 and none of a file without one. It is read to its
    end only where it is counted: else the seconds are those read, enough for the
    samples. A ModelError gives the reason macOS does not read a file."""
    try:
        length, samples = video_worker.file_sound(
            paths.BINARY, path, SAMPLES_PER_SECOND, count, counted
        )
    except APIError as error:
        reason = error.message.removeprefix("sound could not be decoded: ")
        raise ModelError(reason) from None
    return length / SAMPLES_PER_SECOND, samples
