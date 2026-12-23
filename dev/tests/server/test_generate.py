import argparse
import contextlib
import io
import json
import math
import os
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from safetensors.numpy import save_file

from dev.tests.generation_fixtures import (
    BINARY,
    IDEOGRAM,
    PICTURE,
    QWEN,
    REFERENCES,
    STEREO,
    VIDEO,
    Z_IMAGE,
    heic,
    large_photo,
    likeness_reduced,
    png,
    stand_in_video,
    tokenizer_files,
    write_wav,
)
from dev.tests.server_fixtures import keep_stop_signals, with_stop_held
from install import generation_models
from server import denoising, generate

GRID = [1.0, 0.75, 0.25, 0.0]
# An engine that keeps the request it read beside itself, and answers it as the
# behaviour file there says.
ENGINE = """#!{python}
import faulthandler, json, os, pathlib, select, signal, sys, time

command, directory = sys.argv[1:]
root = pathlib.Path(__file__).parent
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGINT])
behaviour = (root / "behaviour").read_text()
def say(**event):
    print(json.dumps(event), flush=True)

def wait_for_a_stop():
    faulthandler.dump_traceback_later(20, exit=True)  # if none comes
    signal.sigwait([signal.SIGINT])
    time.sleep(0.1)  # for another stop to come
    (root / "stops").write_text(str(1 + len(signal.sigpending())))
    sys.exit()

if behaviour == "dies":
    sys.exit(70)
if behaviour == "is killed":
    os.kill(os.getpid(), signal.SIGKILL)
if behaviour == "is stopped":
    sys.exit()
if behaviour == "stops its program":
    select.select([0], [], [])  # until the request comes
    os.kill(os.getppid(), signal.SIGINT)
    wait_for_a_stop()
header = json.loads(sys.stdin.buffer.readline())
if behaviour == "refuses":
    say(event="error", message="too large for this Mac")
    sys.exit(1)
count = sum(
    each["width"] * each["height"] * each.get("channels", 3) * each.get("frames", 1)
    + each.get("samples", 0) * 8
    for each in (
        *header["pictures"],
        *header["keyframes"],
        *header["references"],
        *filter(None, [header["restored"]]),
    )
)
(root / "payload").write_bytes(sys.stdin.buffer.read(count))
(root / "seen").write_text(json.dumps(dict(
    header=header,
    command=command,
    model=directory,
    group=os.getpgrp(),
    tokens=[name for name in {tokens!r} if name in os.environ],
)))

say(event="progress", stage="text", done=1, total=2)
say(event="progress", stage="denoise", done=1, total=6)
if header["preview"]:
    say(event="preview", file="/previews/1.mp4")
if behaviour == "waits":
    wait_for_a_stop()
say(event="done", output=header["output"], seconds=1.5)
"""


class ClosedPipe(io.StringIO):
    """A stdout whose reader has gone."""

    def write(self, text):
        raise BrokenPipeError


class Terminal(io.StringIO):
    def isatty(self):
        return True


class DenoisingTest(unittest.TestCase):
    def test_an_adapters_levels_move_towards_noise_by_each_shift(self):
        steps = denoising.adapter_steps(generation_models.PIKA_FLEX)
        self.assertEqual(len(steps), 6)
        # Half noise has odds of 1: shifted 12 times, 12 to 1.
        self.assertAlmostEqual(steps[2]["sigma"], 12 / 13)
        self.assertAlmostEqual(steps[2]["audio_sigma"], 3 / 4)
        for adapter in {a for m in generation_models.MODELS for a in m.adapters}:
            steps = denoising.adapter_steps(adapter)
            for level, following in (("sigma", "next"), ("audio_sigma", "audio_next")):
                self.assertEqual((steps[0][level], steps[-1][following]), (1, 0))
                for step, after in zip(steps, steps[1:]):
                    self.assertEqual(step[following], after[level])
                    self.assertGreater(step[level], step[following])
            self.assertTrue(all(step["heads"] == [1.0] for step in steps))

    def test_a_schedule_stays_longer_at_high_levels_for_a_larger_picture(self):
        """Those of ComfyUI's Ideogram4Scheduler with 12 steps, 1.25, 2.25, 0.25."""
        schedule = generation_models.named(IDEOGRAM).schedule
        for size, levels in (
            (
                (512, 512),
                "0.999877 0.987404 0.968529 0.940900 0.901955 0.848574 0.777300 "
                "0.684933 0.569758 0.433496 0.283595 0.134501",
            ),
            (
                (1024, 1024),
                "0.999877 0.991061 0.977539 0.957474 0.928622 0.887957 0.831539 "
                "0.754565 0.651908 0.519733 0.358904 0.180175",
            ),
            (
                (4096, 4096),
                "0.999877 0.995510 0.988642 0.978275 0.962990 0.940654 0.908022 "
                "0.860116 0.789279 0.683979 0.528226 0.305336",
            ),
        ):
            with self.subTest(size=size):
                steps = denoising.scheduled_steps(schedule, size)
                self.assertEqual(
                    " ".join(f"{step['sigma']:.6f}" for step in steps), levels
                )
                self.assertEqual(steps[-1]["next"], 0)
                self.assertEqual(
                    [step["next"] for step in steps[:-1]],
                    [step["sigma"] for step in steps[1:]],
                )

    def test_a_picture_models_steps_are_its_files_own(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            config = {"transformer": {"pdd_steps": 3, "pdd_sigmas": GRID}}
            save_file(
                {"weight": np.zeros(1, np.float32)},
                path,
                metadata={"config": json.dumps(config)},
            )
            steps = denoising.stated_steps(path)
        self.assertEqual(
            [(s["sigma"], s["next"]) for s in steps], [*zip(GRID, GRID[1:])]
        )
        self.assertEqual(
            [step["heads"] for step in steps], [[1, 0, 0], [1, 1, 0], [1, 0, 1]]
        )


class KeyframeTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "picture.png"

    def keyframe(self, size):
        """The pixels of the picture at self.path on a frame of a video."""
        args = argparse.Namespace(placed=[(4, self.path)], size=size)
        [(frame, picture)] = generate.read_keyframes(args)
        self.assertEqual((frame, picture.width, picture.height), (4, *size))
        return np.frombuffer(*picture.pixels, np.uint8).reshape(size[1], size[0], 3)

    def test_a_picture_covers_the_video_in_its_own_shape(self):
        # Red, green and blue thirds, three times as wide as high.
        thirds = Image.new("RGB", (96, 32), (0, 255, 0))
        thirds.paste((255, 0, 0), (0, 0, 32, 32))
        thirds.paste((0, 0, 255), (64, 0, 96, 32))
        thirds.save(self.path)
        # The middle one alone fills a square.
        pixels = self.keyframe((64, 64))
        self.assertEqual(pixels[32, 16].tolist(), [0, 255, 0])
        self.assertEqual(pixels[32, 48].tolist(), [0, 255, 0])

    def test_a_picture_of_the_videos_size_is_kept(self):
        noise = np.random.default_rng(0).integers(0, 256, (32, 64, 3), np.uint8)
        Image.fromarray(noise).save(self.path)
        np.testing.assert_array_equal(self.keyframe((64, 32)), noise)

    def test_a_large_photo_stays_sharp(self):
        self.path = large_photo(self.path.with_suffix(".jpg"))
        for size in ((1344, 768), (768, 1344)):
            likeness = likeness_reduced(lambda: self.keyframe(size))
            self.assertGreater(likeness, 30)

    def test_a_picture_is_upright_and_opaque(self):
        image = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (0, 0, 32, 32))
        turned = Image.Exif()
        turned[0x0112] = 6  # its top is on the right
        image.save(self.path, exif=turned)
        pixels = self.keyframe((32, 64))
        self.assertEqual(pixels[4, 16].tolist(), [255, 0, 0])
        self.assertEqual(pixels[60, 16].tolist(), [255, 255, 255])

    def test_a_picture_may_be_of_any_format_macos_reads(self):
        self.path = heic(self.path.with_suffix(".heic"), (64, 64))
        pixels = self.keyframe((64, 64)).astype(int)
        for row, color in ((8, (255, 0, 0)), (56, (0, 0, 255))):
            self.assertLess(abs(pixels[row, 32] - color).max(), 16)


class GenerateTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        keep_stop_signals(self)
        self.root = Path(temporary.name).resolve()
        self.output = self.root / "out.mp4"
        self.engine = self.root / "engine"
        self.engine.mkdir()
        binary = self.engine / "splash"
        binary.write_text(
            ENGINE.format(python=sys.executable, tokens=generate.paths.TOKENS)
        )
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
        self.behave("answers")
        self.installation = self.root / "installation"
        (self.installation / "denoiser").mkdir(parents=True)
        self.own = str(self.installation / "adapter_6/model.safetensors")
        config = {"transformer": {"pdd_sigmas": GRID}}
        save_file(
            {"weight": np.zeros(1, np.float32)},
            self.installation / "denoiser/model.safetensors",
            metadata={"config": json.dumps(config)},
        )
        self.tokenizer = tokenizer_files(self.installation / "tokenizer")
        self.prepared = []
        self.held = threading.Lock()
        self.enterContext(stand_in_video({}))

        # Both may say something on stdout, as an installer does.
        def prepare(selection, progress, steps):
            print("Installing")
            if progress is not None:
                print('{"event": "download"}', file=progress)
            self.prepared.append(selection.model)
            self.steps = steps

        def hold(link):
            print("Another Splash model installation is running; waiting...")
            return self.installation, self.held

        for patch in (
            mock.patch.object(generate.paths, "BINARY", binary),
            mock.patch.object(generate.diffusion, "prepare", prepare),
            mock.patch.object(generate.assembly, "hold", hold),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def behave(self, behaviour):
        (self.engine / "behaviour").write_text(behaviour)

    def generate(self, *arguments, stdout=io.StringIO, stderr=io.StringIO):
        """main's status, stdout and stderr."""
        with (
            contextlib.redirect_stdout(stdout()) as output,
            contextlib.redirect_stderr(stderr()) as said,
        ):
            status = generate.main(["--output", str(self.output), *arguments])
        return status, output.getvalue(), said.getvalue()

    def seen(self):
        return json.loads((self.engine / "seen").read_text())

    def seen_references(self):
        """The request's line, the frames of each of its pictures, and the
        frames and samples of each of its references."""
        header = self.seen()["header"]
        with (self.engine / "payload").open("rb") as payload:

            def frames(each):
                size = each["width"] * each["height"] * each["channels"]
                return [payload.read(size) for _ in range(each["frames"])]

            def samples(each):
                sound = payload.read(8 * each["samples"])
                return np.frombuffer(sound, "<f4").reshape(-1, 2)

            pictures = [frames(each) for each in header["pictures"]]
            given = [(frames(each), samples(each)) for each in header["references"]]
            self.restored = payload.read()
        return header, pictures, given

    def tokens(self, parts):
        """Those of each text, and of pictures of so many squares."""
        tokens = []
        for part in parts:
            if isinstance(part, int):
                part = f"<|vision_start|>{'<|image_pad|>' * part}<|vision_end|>"
            tokens += self.tokenizer.encode(part).ids
        return tokens

    def test_a_video_is_asked_of_the_engine_and_named_on_stdout(self):
        status, output, said = self.generate("a cat", "--seed", "7", "--size", "64x32")
        self.assertEqual((status, output), (0, f"{self.output}\n"), said)
        self.assertEqual(self.prepared, [generation_models.MODELS[0].name])
        seen = self.seen()
        self.assertEqual(seen["command"], "generate")
        self.assertEqual(seen["model"], str(self.installation))
        self.assertEqual(
            seen["header"],
            {
                "tokens": self.tokenizer.encode("a cat").ids,
                "unread": 0,
                "pictures": [],
                "width": 64,
                "height": 32,
                "frames": 124,
                "keyframes": [],
                "references": [],
                "restored": None,
                "pixels": str(self.installation / "pixels/model.safetensors"),
                "adapters": [{"path": self.own, "strength": 1}],
                "steps": denoising.adapter_steps(generation_models.PIKA_FLEX),
                "renoise": True,
                "seed": 7,
                "attention_activations": None,
                "sparse_attention": False,
                "ane": True,
                "preview": False,
                "output": str(self.output),
            },
        )
        self.assertIn("seed 7", said)
        self.assertIn("Denoising\n", said)

    def test_the_engine_gets_no_token(self):
        tokens = {"HF_TOKEN": "hf_of_no_one", "HUGGING_FACE_HUB_TOKEN": "hf_older"}
        with mock.patch.dict(os.environ, tokens):
            status, _, said = self.generate("a cat")
        self.assertEqual((status, self.seen()["tokens"]), (0, []), said)

    def test_a_video_is_made_in_the_steps_asked_for_by_their_adapter(self):
        for steps in (2, 4, 6, 8):
            status, _, said = self.generate("a cat", "--steps", str(steps))
            self.assertEqual(status, 0, said)
            header = self.seen()["header"]
            [adapter] = header["adapters"]
            self.assertEqual(
                Path(adapter["path"]),
                self.installation / f"adapter_{steps}/model.safetensors",
            )
            # Only Pika's goes on with new noise.
            self.assertEqual(
                (len(header["steps"]), header["renoise"]), (steps, steps == 6)
            )

    def test_a_video_attends_sparsely_when_asked_to(self):
        for flags, sparse in ((), False), (["--sparse-attention"], True):
            status, _, said = self.generate("a cat", *flags)
            self.assertEqual(status, 0, said)
            self.assertIs(self.seen()["header"]["sparse_attention"], sparse)

    def test_the_fast_decoder_is_the_engines_when_asked_for(self):
        status, _, said = self.generate("a cat", "--fast-decoder")
        self.assertEqual(status, 0, said)
        self.assertEqual(
            self.seen()["header"]["pixels"],
            str(self.installation / generation_models.FAST_PIXELS),
        )

    def test_the_neural_engine_is_left_out_when_asked(self):
        status, _, said = self.generate("a cat", "--disable-ane")
        self.assertEqual(status, 0, said)
        self.assertFalse(self.seen()["header"]["ane"])

    def test_attention_computes_in_what_is_asked_beside_the_neural_engine(self):
        for asked in ("int8", "bf16"):
            status, _, said = self.generate("a cat", "--attention-activations", asked)
            self.assertEqual(status, 0, said)
            header = self.seen()["header"]
            self.assertEqual(
                (header["attention_activations"], header["ane"]), (asked, True)
            )

    def test_a_picture_is_one_frame_in_the_steps_its_model_states(self):
        output = self.root / "out.png"
        status, _, said = self.generate(
            "a cat", "--model", PICTURE, "--output", str(output)
        )
        self.assertEqual(status, 0, said)
        header = self.seen()["header"]
        self.assertEqual((header["width"], header["height"]), (2048, 2048))
        self.assertEqual((header["frames"], header["renoise"]), (1, False))
        self.assertEqual(header["adapters"], [])
        self.assertEqual(len(header["steps"]), len(GRID) - 1)

    def test_a_picture_is_made_in_the_steps_asked_for(self):
        output = ["--model", QWEN, "--output", str(self.root / "out.png")]
        for steps in ([], ["--steps", "8"]):
            status, _, said = self.generate("a cat", *output, *steps)
            self.assertEqual(status, 0, said)
            header = self.seen()["header"]
            self.assertEqual((len(header["steps"]), header["adapters"]), (8, []))
            self.assertEqual(self.steps, 8)
        status, _, said = self.generate("a cat", *output, "--steps", "4")
        self.assertEqual((status, self.steps), (0, 4), said)
        header = self.seen()["header"]
        # An adapter of the base model, for which what the denoiser was itself
        # distilled by goes.
        self.assertEqual(
            [(Path(a["path"]).parent.name, a["strength"]) for a in header["adapters"]],
            [("distillation", -1), ("adapter_4", 1)],
        )
        levels = [step["sigma"] for step in header["steps"]]
        self.assertEqual(levels, [1.0, 0.95418, 0.89508, 0.704534])

    def test_z_image_reads_a_prompt_alone_in_eight_even_steps(self):
        output = ["--model", Z_IMAGE, "--output", str(self.root / "out.png")]
        status, _, said = self.generate("a cat", *output)
        self.assertEqual(status, 0, said)
        header = self.seen()["header"]
        self.assertEqual((header["width"], header["height"]), (1024, 1024))
        turn = "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n"
        self.assertEqual((header["tokens"], header["unread"]), (self.tokens([turn]), 0))
        self.assertEqual((header["adapters"], header["references"]), ([], []))
        # What a shift of 3 makes of levels an eighth apart.
        for number, step in enumerate(header["steps"]):
            level = 1 - number / 8
            self.assertAlmostEqual(step["sigma"], 3 * level / (1 + 2 * level))
        self.assertEqual((len(header["steps"]), step["next"]), (8, 0))

    def test_keyframes_are_read_by_the_text_encoder_and_the_denoiser(self):
        first = png(self.root / "first.png", (64, 32), (255, 0, 0))
        last = png(self.root / "last.png", (64, 32), (0, 0, 255))
        status, _, said = self.generate(
            *("a cat", "--size", "64x32", "--seconds", "1"),
            *("--first-frame", str(first), "--last-frame", str(last)),
        )
        self.assertEqual(status, 0, said)
        header = self.seen()["header"]
        size = {"width": 64, "height": 32}
        self.assertEqual(header["pictures"], [{**size, "channels": 3, "frames": 1}] * 2)
        self.assertEqual(header["frames"], 39)
        self.assertEqual(
            header["keyframes"], [{"frame": 0, **size}, {"frame": 38, **size}]
        )
        red, blue = bytes((255, 0, 0)) * 2048, bytes((0, 0, 255)) * 2048
        self.assertEqual((self.engine / "payload").read_bytes(), (red + blue) * 2)
        # One token a 32x32 square, between the vision tokens, after its label.
        parts = ["<Picture 1>: ", 2, "<Picture 2>: ", 2, "a cat"]
        self.assertEqual(header["tokens"], self.tokens(parts))

    @unittest.skipUnless(BINARY.exists(), "the engine is not built")
    def test_references_are_read_by_the_text_encoder_and_the_denoiser(self):
        picture = png(self.root / "fox.png", (300, 200), (255, 0, 0))
        voice = write_wav(self.root / "voice.wav", 2, STEREO)
        # Its sound is all that is in it: the stand-in has the frames.
        video = write_wav(self.root / "walk.wav", 2, STEREO)
        files = [f"--reference={path}" for path in (picture, video, voice)]
        with stand_in_video({video: (60, 30)}):
            status, _, said = self.generate("a cat", "--seconds", "1.5", *files)
        self.assertEqual(status, 0, said)
        self.assertEqual(self.prepared, [REFERENCES])
        header, pictures, given = self.seen_references()
        self.assertEqual(header["keyframes"], [])
        self.assertEqual((header["width"], header["height"]), (832, 480))
        self.assertEqual(header["frames"], 39)
        # The picture as the model has it, and the video: 48 frames at 24 a
        # second, cut to the 39 made, of which every 12th is read, in pairs.
        large = {"width": 1536, "height": 1024, "channels": 3}
        small = {"width": 832, "height": 480, "channels": 3}
        self.assertEqual(
            header["pictures"],
            [{**large, "frames": 1}, *[{**small, "frames": 2}] * 2],
        )
        self.assertEqual(
            header["references"],
            [
                {**large, "frames": 1, "samples": 0},
                {**small, "frames": 39, "samples": 52000},
                {"width": 0, "height": 0, "channels": 3, "frames": 0, "samples": 52000},
            ],
        )
        red = bytes((255, 0, 0)) * (1536 * 1024)
        self.assertEqual((pictures[0], given[0][0]), ([red], [red]))
        frames, sound = given[1]
        self.assertEqual(pictures[1], [frames[0], frames[12]])
        self.assertEqual(pictures[2], [frames[24], frames[36]])
        self.assertEqual([frame[0] for frame in frames[:6]], [0, 1, 3, 4, 5, 6])
        for sound in (sound, given[2][1]):
            left, right = np.abs(sound).max(0)
            self.assertAlmostEqual(left, STEREO[0], delta=0.01)
            self.assertAlmostEqual(right, STEREO[1], delta=0.01)
        # Each label and time alone, then the prompt.
        parts = ["<Picture 1>: ", 1536, "<Audio 1>: ", "<Video 1>: "]
        parts += ["<0.2 seconds>", 390, "<1.2 seconds>", 390, "<Audio 2>: ", "a cat"]
        self.assertEqual(header["tokens"], self.tokens(parts))
        # The person is told which is which.
        self.assertIn(f"{picture} is <Picture 1>\n", said)
        self.assertIn(f"{video} is <Video 1>, its sound <Audio 1>\n", said)
        self.assertIn(f"{voice} is <Audio 2>\n", said)

    def test_a_picture_is_edited_in_its_own_shape(self):
        output = ["--model", PICTURE, "--output", str(self.root / "out.png")]
        first = png(self.root / "first.png", (1920, 1080), (255, 0, 0))
        second = png(self.root / "second.png", (500, 500), (0, 0, 255))
        files = ["--reference", str(first), "--reference", str(second)]
        for size, made in (([], (2720, 1536)), (["--size", "64x32"], (64, 32))):
            with self.subTest(size=size):
                status, _, said = self.generate("a cat", *output, *files, *size)
                self.assertEqual(status, 0, said)
                header, pictures, given = self.seen_references()
                self.assertEqual((header["width"], header["height"]), made)
        self.assertEqual(self.prepared, [PICTURE] * 2)
        read, had = (1824, 1024), (1920, 1056)
        sizes = [
            [(each["width"], each["height"], each["frames"]) for each in header[name]]
            for name in ("pictures", "references")
        ]
        square = (1024, 1024, 1)
        self.assertEqual(sizes, [[(*read, 1), square], [(*had, 1), square]])
        red, blue = bytes((255, 0, 0)), bytes((0, 0, 255))
        self.assertEqual(pictures[0], [red * math.prod(read)])
        self.assertEqual(given[0][0], [red * math.prod(had)])
        self.assertEqual(pictures[1], [blue * 1024**2])
        self.assertEqual(given[1][0], [blue * 1024**2])
        # Without the brackets the prompt and a video's labels have.
        parts = ["Picture 1: ", 1824, "Picture 2: ", 1024, "a cat"]
        self.assertEqual(header["tokens"], self.tokens(parts))
        self.assertIn(f"{first} is <Picture 1>\n", said)

    def test_an_edit_does_not_start_from_the_noise_its_picture_was_made_from(self):
        red = png(self.root / "red.png", (64, 32), (255, 0, 0))
        blue = png(self.root / "blue.png", (64, 32), (0, 0, 255))
        command = ["a cat", "--model", QWEN, "--size", "64x32"]
        command += ["--output", str(self.root / "out.png")]

        def seed(given, *files):
            files = [f"--reference={file}" for file in files]
            status, _, said = self.generate(*command, "--seed", str(given), *files)
            self.assertEqual(status, 0, said)
            self.assertIn(f"seed {given}", said)
            return self.seen()["header"]["seed"]

        self.assertEqual(seed(7), 7)
        self.assertEqual(seed(7, red), seed(7, red))
        edits = [seed(7, red), seed(8, red), seed(2**64 - 1, red)]
        edits += [seed(7, blue), seed(7, red, blue)]
        self.assertEqual(len({7, *edits}), 6)

    def test_a_strip_is_edited_at_a_size_given_alone(self):
        strip = png(self.root / "strip.png", (4096, 50))
        edit = ["a cat", "--model", QWEN, "--reference", str(strip)]
        edit += ["--output", str(self.root / "out.png")]
        status, _, said = self.generate(*edit)
        self.assertEqual((status, self.prepared), (1, []))
        self.assertIn(f"{strip} is 4096x50, too long for the default size", said)
        status, _, said = self.generate(*edit, "--size", "8192x96")
        self.assertEqual(status, 0, said)

    def test_a_picture_at_a_time_is_a_keyframe_among_the_first_and_the_last(self):
        # Its name holds an = itself, and it is given before an earlier one.
        green = png(self.root / "a=b.png", (64, 32), (0, 255, 0))
        blue = png(self.root / "blue.png", (64, 32), (0, 0, 255))
        red = png(self.root / "red.png", (64, 32), (255, 0, 0))
        status, _, said = self.generate(
            *("a cat", "--size", "64x32", "--seconds", "1", "--last-frame", str(blue)),
            *("--keyframe", f"{green}=1", "--keyframe", f"{red}=0.5"),
        )
        self.assertEqual(status, 0, said)
        keyframes = self.seen()["header"]["keyframes"]
        self.assertEqual([keyframe["frame"] for keyframe in keyframes], [12, 25, 38])
        pixels = b"".join(
            bytes(color) * 2048 for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))
        )
        self.assertEqual((self.engine / "payload").read_bytes(), pixels * 2)

    def test_qwens_pictures_are_in_its_template_and_keep_their_transparency(self):
        # Its release adds no tokens, and its denoiser's file states no levels.
        (self.installation / "tokenizer/tokenizer_config.json").unlink()
        (self.installation / "denoiser/model.safetensors").unlink()
        first = self.root / "first.png"
        image = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (0, 0, 32, 32))
        image.save(first)
        second = png(self.root / "second.png", (500, 500), (0, 0, 255))
        output = ["--model", QWEN, "--output", str(self.root / "out.png")]
        files = ["--reference", str(first), "--reference", str(second)]
        system = (
            "<|im_start|>system\n"
            "Comprehend and analyze the provided prompt.<|im_end|>\n"
        )
        template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        prompt = "\nput it on <image2>"
        read = "".join(
            f"{label}<|vision_start|>{'<|image_pad|>' * squares}<|vision_end|>"
            for label, squares in (("<image1>", 45 * 23), (" <image2>", 32 * 32))
        )
        for arguments, made, pictures in (
            ([], (2048, 2048), ""),
            (files, (2912, 1440), read),
        ):
            with self.subTest(arguments=arguments):
                status, _, said = self.generate(prompt, *output, *arguments)
                self.assertEqual(status, 0, said)
                header, shown, given = self.seen_references()
                self.assertEqual((header["width"], header["height"]), made)
                text = system + template.format(pictures + prompt)
                self.assertEqual(header["tokens"], self.tokenizer.encode(text).ids)
                unread = len(self.tokenizer.encode(system).ids)
                self.assertEqual(header["unread"], unread)
        self.assertIn(f"{first} is <image1>\n{second} is <image2>\n", said)
        levels = [1, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
        self.assertEqual(
            [(s["sigma"], s["next"], s["heads"]) for s in header["steps"]],
            [(*step, [1]) for step in zip(levels, [*levels[1:], 0])],
        )
        self.assertEqual((header["renoise"], header["adapters"]), (False, []))
        # Both encoders have a picture at one size, the text encoder over white.
        sizes = [
            {"width": 1440, "height": 736, "frames": 1},
            {"width": 1024, "height": 1024, "frames": 1},
        ]
        self.assertEqual(
            header["pictures"], [{**size, "channels": 3} for size in sizes]
        )
        self.assertEqual(
            header["references"],
            [{**size, "channels": 4, "samples": 0} for size in sizes],
        )
        rgb = np.frombuffer(*shown[0], np.uint8).reshape(736, 1440, 3)
        rgba = np.frombuffer(*given[0][0], np.uint8).reshape(736, 1440, 4)
        for column, seen, had in (
            (100, [255, 0, 0], [255, 0, 0, 255]),
            (1340, [255, 255, 255], [0, 0, 0, 0]),
        ):
            self.assertEqual(rgb[300, column].tolist(), seen)
            self.assertEqual(rgba[300, column].tolist(), had)
        self.assertEqual(given[1][0], [bytes((0, 0, 255, 255)) * 1024**2])

    def test_ideogram_edits_at_its_pictures_own_size_and_restores_it(self):
        (self.installation / "tokenizer/tokenizer_config.json").unlink()
        first = png(self.root / "first.png", (610, 590), (255, 0, 0))
        second = png(self.root / "second.png", (256, 320), (0, 0, 255))
        output = ["--model", IDEOGRAM, "--output", str(self.root / "out.png")]
        files = ["--reference", str(first), "--reference", str(second)]
        opened, closed = "<|im_start|>user\n", "<|im_end|>\n"
        whole = {"width": 610, "height": 590, "channels": 3, "frames": 1}
        for arguments, made, restored in (
            ([], (2048, 2048), None),
            (files, (608, 576), whole),
            ([*files, "--no-snapback"], (608, 576), whole | {"frames": 0}),
            ([*files, "--size", "608x576"], (608, 576), None),
            ([*files, "--size", "512x512"], (512, 512), None),
            ([*files, "--size", "512x512", "--no-snapback"], (512, 512), None),
        ):
            with self.subTest(arguments=arguments):
                status, _, said = self.generate("a cat", *output, *arguments)
                self.assertEqual(status, 0, said)
                header, shown, given = self.seen_references()
                self.assertEqual((header["width"], header["height"]), made)
                self.assertEqual(header["restored"], restored)
                frames = restored["frames"] if restored else 0
                pixels = bytes((255, 0, 0)) * (610 * 590 * frames)
                self.assertEqual(self.restored, pixels)
                size = "610x590" if restored else "x".join(map(str, made))
                self.assertIn(f"Making out.png: {size}, 1 frame", said)
                # Its text encoder reads the prompt alone, and with pictures no turn
                # after it.
                self.assertEqual((shown, header["unread"]), ([], 0))
                after = "" if given else "<|im_start|>assistant\n"
                text = f"{opened}a cat{closed}{after}"
                self.assertEqual(header["tokens"], self.tokenizer.encode(text).ids)
                schedule = generation_models.named(IDEOGRAM).schedule
                self.assertEqual(
                    header["steps"], denoising.scheduled_steps(schedule, made)
                )
                if given:
                    self.assertIn(f"{first} is image 1\n{second} is image 2\n", said)
                    had = [(608 * 576, (255, 0, 0)), (256 * 320, (0, 0, 255))]
                    self.assertEqual(
                        [frames for frames, _ in given],
                        [[bytes(color) * count] for count, color in had],
                    )
        # A size that is the picture's own restores it too.
        files = ["--reference", str(second), "--size", "256x320"]
        status, _, said = self.generate("a cat", *output, *files)
        self.assertEqual(status, 0, said)
        header, _, _ = self.seen_references()
        self.assertEqual(
            header["restored"],
            {"width": 256, "height": 320, "channels": 3, "frames": 1},
        )
        self.assertEqual(self.restored, bytes((0, 0, 255)) * (256 * 320))

    def test_a_prompt_longer_than_ideogram_reads_is_refused(self):
        output = ["--model", IDEOGRAM, "--output", str(self.root / "out.png")]
        status, _, said = self.generate("a cat " * 2000, *output)
        self.assertEqual(status, 1)
        self.assertRegex(said, f"tokens long, and {IDEOGRAM} reads 2,048: shorten it")

    def test_the_prompt_reads_the_tokens_the_release_adds(self):
        self.generate("<d>hi</d>")
        tokens = self.seen()["header"]["tokens"]
        count = self.tokenizer.get_vocab_size()
        self.assertEqual(tokens, [count, *self.tokenizer.encode("hi").ids, count + 1])

    def test_a_tokenizer_that_does_not_open_is_refused(self):
        path = self.installation / "tokenizer/tokenizer.json"
        path.write_text("{")
        status, output, _ = self.generate("a cat", "--json")
        self.assertEqual(status, 1)
        event = json.loads(output.splitlines()[-1])
        self.assertEqual(event["event"], "error")
        self.assertIn(f"tokenizer {path} does not open: ", event["message"])

    def test_a_users_adapters_follow_the_models_own(self):
        style = self.root / "a=b.safetensors"
        save_file({"weight": np.zeros(1, np.float32)}, style)
        status, _, said = self.generate(
            "a cat", "--adapter", str(style), "--adapter", f"{style}=0.5"
        )
        self.assertEqual(status, 0, said)
        self.assertEqual(
            self.seen()["header"]["adapters"],
            [
                {"path": self.own, "strength": 1},
                {"path": str(style), "strength": 1},
                {"path": str(style), "strength": 0.5},
            ],
        )

    def test_an_adapter_is_scaled_as_diffusers_states_in_its_file(self):
        path = self.root / "style.safetensors"

        def run(stated):
            save_file(
                {"weight": np.zeros(1, np.float32)},
                path,
                metadata={"lora_adapter_metadata": stated},
            )
            return self.generate("a cat", "--adapter", f"{path}=0.5")

        # Of a pipeline, of a model alone, and by the square root of the rank.
        pipeline = {"r": 16, "lora_alpha": 4, "rank_pattern": {}, "alpha_pattern": {}}
        for stated, strength in (
            ({f"transformer.{name}": pipeline[name] for name in pipeline}, 0.125),
            (pipeline, 0.125),
            ({**pipeline, "use_rslora": True}, 0.5),
        ):
            status, _, said = run(json.dumps(stated))
            self.assertEqual(status, 0, said)
            [_, adapter] = self.seen()["header"]["adapters"]
            self.assertEqual(adapter, {"path": str(path), "strength": strength})

        prepared = len(self.prepared)
        status, _, said = run(json.dumps({**pipeline, "alpha_pattern": {"to_q": 8}}))
        self.assertEqual(status, 1)
        self.assertIn(f"error: adapter {path} scales some modules differently", said)
        for stated in (
            "{'r': 16}",
            "null",
            "[16]",
            '{"lora_alpha": 4}',
            '{"r": 0, "lora_alpha": 4}',
            '{"r": 1, "lora_alpha": NaN}',
            '{"r": 1, "lora_alpha": Infinity}',
            '{"r": 1e-300, "lora_alpha": 1e300}',
            f'{{"r": 1, "lora_alpha": 1{"0" * 400}}}',
            "[" * 100_000,
        ):
            with self.subTest(stated=stated[:40]):
                status, _, said = run(stated)
                self.assertEqual(status, 1)
                self.assertIn(f"error: adapter {path} states its scale in", said)
        path.write_text("no tensors")
        status, _, said = self.generate("a cat", "--adapter", str(path))
        self.assertEqual(status, 1)
        self.assertIn(f"error: adapter {path} does not open: ", said)
        path.chmod(0)
        status, _, said = self.generate("a cat", "--adapter", str(path))
        self.assertEqual(status, 1)
        self.assertIn(f"Permission denied: '{path}'", said)
        self.assertEqual(len(self.prepared), prepared)

    def test_the_model_is_held_while_the_engine_runs(self):
        held = []
        with mock.patch.object(
            generate.Report, "__call__", lambda *_: held.append(self.held.locked())
        ):
            self.generate("a cat")
        self.assertEqual(held, [True, True, True])
        self.assertFalse(self.held.locked())

    def test_no_pixels_are_held_while_the_engine_runs(self):
        """It fits the model into the memory that is free."""
        picture = png(self.root / "fox.png", (64, 64))
        held = []

        def measure(_, event):
            if event.get("stage") == "denoise":
                held.append(tracemalloc.get_traced_memory()[0])

        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        with mock.patch.object(generate.Report, "__call__", measure):
            self.generate("a cat", "--reference", str(picture))
        [given] = self.seen()["header"]["references"]
        self.assertLess(held[0], given["width"] * given["height"] * 3)

    def test_a_terminal_shows_the_progress_in_one_line_and_ends_it(self):
        picture = png(self.root / "fox.png", (64, 64))
        _, _, said = self.generate(
            "a cat", "--reference", str(picture), stderr=Terminal
        )
        reading = "\rReading the files: 0%\033[K\rReading the files: 100%\033[K\n"
        self.assertTrue(said.startswith(f"{reading}{picture} is <Picture 1>\n"), said)
        progress = "\rReading the prompt: 50%\033[K\rDenoising: 16%\033[K\n"
        self.assertTrue(said.endswith(progress + "Done in 1.5 s\n"), said)

    def test_json_passes_the_installers_and_the_engines_events_on(self):
        picture = png(self.root / "fox.png", (64, 64), (255, 0, 0))
        status, output, _ = self.generate(
            "a cat", "--json", "--reference", str(picture)
        )
        events = [json.loads(line) for line in output.splitlines()]
        self.assertEqual(status, 0)
        self.assertEqual(
            [event["event"] for event in events],
            ["progress"] * 2
            + ["reference", "download", "progress", "progress", "done"],
        )
        reading = {"event": "progress", "stage": "read", "total": 1}
        self.assertEqual(
            events[:3],
            [
                {**reading, "done": 0},
                {**reading, "done": 1},
                {"event": "reference", "path": str(picture), "labels": ["<Picture 1>"]},
            ],
        )
        self.assertEqual(events[-1]["output"], str(self.output))

        # Qwen's has no decoder for previews.
        qwen = ["--preview", "--model", QWEN, "--output", str(self.root / "out.png")]
        for arguments, told in ([], []), (["--preview"], ["preview"]), (qwen, []):
            status, output, _ = self.generate("a cat", "--json", *arguments)
            events = [json.loads(line) for line in output.splitlines()]
            self.assertEqual(status, 0)
            self.assertEqual(
                [event["event"] for event in events],
                ["download", "progress", "progress", *told, "done"],
            )

    def test_a_failure_is_told_as_the_output_is(self):
        broken = self.root / "broken.png"
        broken.write_text("no picture")
        empty = self.root / "empty.png"
        empty.touch()
        # Stretched to the video's size, its pixels are more than a pipe holds:
        # an engine that ends before it reads them leaves some unwritten.
        picture = str(png(self.root / "picture.png", (64, 32), (255, 0, 0)))
        for behaviour, arguments, message in (
            ("refuses", [], "too large for this Mac"),
            ("refuses", ["--first-frame", picture], "too large for this Mac"),
            ("dies", [], "the engine exited with status 70"),
            ("dies", ["--first-frame", picture], "the engine exited with status 70"),
            ("is killed", [], "the engine was killed by SIGKILL, likely because"),
            ("is stopped", [], "the engine was stopped"),
            ("answers", ["--first-frame", str(broken)], f"{broken} is no image"),
            ("answers", ["--first-frame", str(empty)], f"{empty} is no image"),
            ("answers", ["--reference", str(broken)], f"{broken} is no image, video"),
        ):
            with self.subTest(behaviour=behaviour, arguments=arguments):
                self.behave(behaviour)
                self.prepared.clear()
                status, output, said = self.generate("a cat", *arguments)
                self.assertEqual((status, output), (1, ""))
                self.assertIn(f"error: {message}", said)
                status, output, _ = self.generate("a cat", "--json", *arguments)
                event = json.loads(output.splitlines()[-1])
                self.assertEqual((status, event["event"]), (1, "error"))
                self.assertIn(message, event["message"])
                ended = behaviour in ("dies", "is killed", "is stopped")
                self.assertEqual(event.get("fault"), "engine" if ended else None)
                # A file is read before a model is downloaded for it.
                self.assertEqual(bool(self.prepared), behaviour != "answers")

    def test_the_program_exits_with_mains_status(self):
        # Of no picture, which ends it before it installs a model.
        broken = self.root / "broken.png"
        broken.write_text("no picture")
        command = [sys.executable, "-B", "-m", "server.generate", "a cat"]
        command += ["--output", self.output, "--first-frame", broken]

        def run(command):
            program = subprocess.run(
                command, cwd=generate.paths.ROOT, capture_output=True, text=True
            )
            return program.returncode, program.stdout, program.stderr

        status, output, said = run(command)
        self.assertEqual((status, output), (1, ""))
        self.assertIn(f"error: {broken} is no image", said)
        for number in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                stopped = run(with_stop_held(command, number))
                self.assertEqual(stopped, (128 + number, "", ""))

    def test_a_reader_that_has_gone_ends_it_without_a_word(self):
        for behaviour, *arguments in (
            ("answers",),
            ("answers", "--json"),
            ("dies", "--json"),
        ):
            with self.subTest(behaviour=behaviour, arguments=arguments):
                self.behave(behaviour)
                status, _, said = self.generate("a cat", *arguments, stdout=ClosedPipe)
                self.assertEqual(status, 128 + signal.SIGPIPE)
                self.assertNotIn("error", said)

    def test_a_stop_reaches_the_engine_once_and_waits_for_it(self):
        self.behave("waits")
        for number in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signal=number.name):
                (self.engine / "stops").unlink(missing_ok=True)
                report = generate.Report.__call__

                def stop(self, event):
                    report(self, event)
                    if event["stage"] == "denoise":
                        os.kill(os.getpid(), number)

                with mock.patch.object(generate.Report, "__call__", stop):
                    status, output, _ = self.generate("a cat")
                self.assertEqual((status, output), (128 + number, ""))
                self.assertEqual((self.engine / "stops").read_text(), "1")
                # A kill of this program's group takes it too.
                self.assertEqual(self.seen()["group"], os.getpgrp())

    def test_a_stop_ends_a_request_the_engine_has_not_read(self):
        self.behave("stops its program")
        picture = png(self.root / "picture.png", (64, 32), (255, 0, 0))
        status, output, said = self.generate("a cat", "--first-frame", str(picture))
        self.assertEqual((status, output), (128 + signal.SIGINT, ""), said)
        self.assertEqual((self.engine / "stops").read_text(), "1")


class ArgumentsTest(unittest.TestCase):
    def parse(self, *arguments):
        parser = argparse.ArgumentParser(prog="splash generate")
        generate.add_arguments(parser)
        args = parser.parse_args(arguments)
        generate.check_arguments(parser, args)
        return args

    def refusal(self, *arguments):
        with (
            contextlib.redirect_stderr(io.StringIO()) as said,
            self.assertRaises(SystemExit) as refused,
        ):
            self.parse(*arguments)
        self.assertEqual(refused.exception.code, 2)
        return said.getvalue()

    def test_what_is_not_asked_for_is_the_models(self):
        given = ["--reference", __file__]
        for model in generation_models.MODELS:
            needed = given if model.video and model.references else []
            args = self.parse("a cat", "--model", model.name.lower(), *needed)
            self.assertIs(args.model, model)
            self.assertEqual(args.size, model.size)
            self.assertEqual(args.output.parent, Path.cwd())
            self.assertEqual(args.output.suffix, ".mp4" if model.video else ".png")
        self.assertIs(self.parse("a cat").model, generation_models.MODELS[0])
        args = self.parse("a cat", *given, *given)
        self.assertEqual(args.model.name, REFERENCES)
        self.assertEqual(args.reference, [Path(__file__)] * 2)
        self.assertEqual(self.parse("a cat").seconds, 5)
        for name in ("seed", "output"):
            values = {getattr(self.parse("a cat"), name) for _ in range(2)}
            self.assertEqual(len(values), 2, name)
        parser = argparse.ArgumentParser()
        generate.add_arguments(parser)
        for model in generation_models.MODELS:
            self.assertIn("x".join(map(str, model.size)), parser.format_help())

    def test_a_videos_frames_are_the_fewest_the_model_makes_that_last_as_long(self):
        for seconds in (0.1, 1, 4, 5, 10, 15):
            frames = generate.frame_count(seconds)
            self.assertEqual(frames % 17, 5)
            self.assertGreaterEqual(frames, seconds * 24)
            self.assertTrue(frames == 5 or frames - 17 < seconds * 24)
        self.assertEqual(generate.frame_count(5), 124)

    def test_a_keyframe_goes_to_the_nearest_frame_that_ends_a_latent(self):
        # Latents of 1, 4, 4, 4 and 4 frames end at 0, 4, 8, 12, 16, 17, 21, 25.
        for seconds, frame in ((0, 0), (0.1, 4), (0.5, 12), (0.7, 17), (1, 25)):
            args = self.parse("a", "--keyframe", f"{__file__}={seconds}")
            self.assertEqual(args.placed, [(frame, Path(__file__))])
        ends = ["--first-frame", __file__, "--last-frame", __file__]
        args = self.parse("a", *ends, "--keyframe", f"{__file__}=5")
        self.assertEqual([frame for frame, _ in args.placed], [0, 119, 123])

    def test_what_a_model_cannot_make_is_refused(self):
        here = __file__
        long = "a" * 300
        for arguments, said in (
            ([" "], "the prompt is empty"),
            (["a", "--model", "owner/other"], "is not one of Comfy-Org/MiniMax-H3"),
            (["a", "--size", "100x64"], "multiples of 32"),
            (["a", "--size", "0x64"], "multiples of 32"),
            (["a", "--size", "wide"], "multiples of 32"),
            (["a", "--size", "16416x32"], "up to 16384"),
            (["a", "--size", "1376x768"], "more than the 1,032,192 pixels"),
            (["a", "--seconds", "16"], "at most 15"),
            (["a", "--seconds", "nan"], "at most 15"),
            (["a", "--seconds", "0"], "above 0"),
            (["a", "--port", "8000"], "--port is for --rewrite"),
            (["a", "--rewrite", "--port", "0"], "between 1 and 65535"),
            (["a", "--rewrite", "--output", "a.txt"], "--rewrite prints the prompt"),
            (["a", "--rewrite", "--keyframe", f"{here}=1"], "takes no --keyframe"),
            (["a", "--rewrite", "--steps", "2"], "takes no --steps"),
            (["a", "--rewrite", "--fast-decoder"], "takes no --fast-decoder"),
            (["a", "--rewrite", "--sparse-attention"], "takes no --sparse-attention"),
            (["a", "--rewrite", "--disable-ane"], "takes no --disable-ane"),
            (
                ["a", "--rewrite", "--attention-activations", "bf16"],
                "takes no --attention-activations",
            ),
            (["a", "--attention-activations", "auto"], "invalid choice: 'auto'"),
            (["a", "--rewrite", "--adapter", here], "takes no --adapter"),
            (["a", "--rewrite", "--seed", "0"], "takes no --seed"),
            (["a", "--rewrite", "--json", "--preview"], "takes no --preview"),
            (["a", "--preview"], "--preview is for --json"),
            (
                ["a", "--rewrite", "--model", QWEN],
                f"writes no prompt for {QWEN}: leave it out, or name one of Comfy-Org/"
                f"MiniMax-H3, {REFERENCES}, {PICTURE}, {IDEOGRAM}\n",
            ),
            # In 16 bits like the one that was asked for.
            (
                ["a", "--rewrite", "--model", f"{QWEN}-BF16"],
                f"name one of {VIDEO}:BF16, {REFERENCES}-BF16, {PICTURE}:BF16, "
                f"{IDEOGRAM}:BF16\n",
            ),
            (
                ["a", "--model", f"{VIDEO}:BF16", "--reference", here],
                f"name one of {REFERENCES}-BF16, {PICTURE}:BF16, {QWEN}-BF16, "
                f"{IDEOGRAM}:BF16\n",
            ),
            (
                ["a", "--model", f"{PICTURE}:BF16", "--output", "a.mp4"],
                f"for a .mp4 file, name --model {VIDEO}:BF16\n",
            ),
            (
                ["a", "--model", QWEN, "--size", "2432x1792"],
                "more than the 4,300,800 pixels",
            ),
            (
                ["a", "--model", IDEOGRAM, "--size", "4096x4128"],
                "more than the 16,777,216 pixels",
            ),
            (
                ["a", "--model", IDEOGRAM, "--size", "224x512"],
                "a side must be from 256 to 8192 pixels and at most 6 times the other",
            ),
            (
                ["a", "--model", IDEOGRAM, "--size", "1792x256"],
                "a side must be from 256 to 8192 pixels and at most 6 times the other",
            ),
            (
                ["a", "--model", IDEOGRAM, "--no-snapback"],
                "--no-snapback is for an image that an Ideogram model edits",
            ),
            (
                ["a", "--model", QWEN, "--reference", here, "--no-snapback"],
                "--no-snapback is for an image that an Ideogram model edits",
            ),
            (["a", "--seed", "-1"], "whole number"),
            (["a", "--seed", str(2**64)], "below 2^64"),
            (["a", "--first-frame", "missing.png"], "no such file: missing.png"),
            (["a", "--last-frame", "~nobody/a.png"], "no such file: ~nobody/a.png"),
            (["a", "--first-frame", long], "no such file: aaa"),
            (["a", "--keyframe", "missing.png=1"], "no such file: missing.png"),
            (["a", "--keyframe", here], "must be FILE=SECONDS"),
            (["a", "--keyframe", f"{here}=-1"], "must be FILE=SECONDS"),
            (["a", "--keyframe", f"{here}=nan"], "must be FILE=SECONDS"),
            (["a", "--keyframe", f"{here}=5.1"], "past the end of a video of 5"),
            (["a", "--first-frame", here, "--keyframe", f"{here}=0"], "the same frame"),
            (["a", "--adapter", "missing=1"], "no such file: missing"),
            (["a", "--adapter", f"{long}=1"], "no such file: aaa"),
            (["a", "--adapter", f"{here}=0,5"], "must be FILE or FILE=STRENGTH"),
            (["a", "--adapter", f"{here}=1e999"], "must be FILE or FILE=STRENGTH"),
            (["a", "--output", "missing/a.mp4"], "no such directory"),
            (["a", "--output", f"{long}/a.mp4"], "no such directory"),
            (["a", "--output", f"{long}.mp4"], "File name too long"),
            (
                ["a", "--output", "a.png"],
                "makes a .mp4 file, not a.png: for a .png file, name --model "
                + PICTURE,
            ),
            (
                ["a", "--reference", __file__, "--output", "a.png"],
                f"{REFERENCES} makes a .mp4 file, not a.png: for a .png file, name "
                f"--model {PICTURE}",
            ),
            (
                ["a", "--model", PICTURE, "--output", "a.mp4"],
                "makes a .png file, not a.mp4: for a .mp4 file, name --model "
                + generation_models.MODELS[0].name,
            ),
            (
                ["a", "--model", PICTURE, "--output", "a.jpg"],
                f"{PICTURE} makes a .png file, not a.jpg: end the name in .png",
            ),
            (["a", "--model", PICTURE, "--seconds", "5"], "--seconds is for a video"),
            (["a", "--reference", "missing.png"], "no such file: missing.png"),
            (["a", "--model", REFERENCES], "needs a --reference"),
            (
                [
                    "a",
                    "--model",
                    generation_models.MODELS[0].name,
                    "--reference",
                    __file__,
                ],
                f"takes no --reference: leave --model out, or name one of {REFERENCES}",
            ),
            (
                ["a", "--reference", here, "--keyframe", f"{here}=1"],
                "do not go with --reference: give the image as a reference",
            ),
            (
                ["a", "--reference", __file__, "--first-frame", __file__],
                "do not go with --reference: give the image as a reference",
            ),
            (["a", "--steps", "3"], "argument --steps: invalid choice"),
            (
                ["a", "--model", PICTURE, "--steps", "6"],
                f"{PICTURE} makes an image in a fixed number of steps, not 6",
            ),
            (
                ["a", "--model", QWEN, "--steps", "6"],
                f"{QWEN} makes an image in 8 or 4 steps, not 6",
            ),
            (
                ["a", "--model", Z_IMAGE, "--steps", "4"],
                f"{Z_IMAGE} makes an image in 8 steps, not 4",
            ),
            (
                ["a", "--model", Z_IMAGE, "--reference", __file__],
                f"{Z_IMAGE} takes no --reference: leave --model out",
            ),
            (
                ["a", "--reference", __file__, "--steps", "2"],
                f"{REFERENCES} makes a video in 6 steps, not 2",
            ),
            (
                ["a", "--model", PICTURE, "--fast-decoder"],
                "--fast-decoder is for a video",
            ),
            (
                ["a", "--model", PICTURE, "--last-frame", here],
                "--last-frame is for a video",
            ),
            (
                ["a", "--model", PICTURE, "--keyframe", f"{here}=1"],
                "--keyframe is for a video",
            ),
        ):
            with self.subTest(arguments=arguments):
                self.assertIn(said, self.refusal(*arguments))

    def test_an_output_that_cannot_be_written_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve() / "a.mp4"
            directory.mkdir()
            said = self.refusal("a", "--output", str(directory))
            self.assertIn(f"cannot write {directory}: Is a directory", said)
            kept = directory / "kept.mp4"
            kept.touch(0o444)
            said = self.refusal("a", "--output", str(kept))
            self.assertIn(f"cannot write {kept}: Permission denied", said)
            directory.chmod(0o555)
            said = self.refusal("a", "--output", str(directory / "b.mp4"))
            self.assertIn(f"cannot write to {directory}", said)
            # Nor the output it names itself.
            with contextlib.chdir(directory):
                self.assertIn(f"cannot write to {directory}", self.refusal("a"))

    def test_an_output_that_is_a_link_is_what_it_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            link = directory / "link.mp4"
            for target in ("there.mp4", "new.mp4"):
                link.unlink(missing_ok=True)
                link.symlink_to(target)
                (directory / "there.mp4").touch()
                args = self.parse("a", "--output", str(link))
                self.assertEqual(args.output, directory / target)

    def test_an_adapters_strength_follows_its_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x=2"
            path.touch()
            for value, strength in ((f"{path}", 1.0), (f"{path}=-0.5", -0.5)):
                [(file, given)] = self.parse("a", "--adapter", value).adapter
                self.assertEqual((file, given), (path, strength))


if __name__ == "__main__":
    unittest.main()
