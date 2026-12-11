"""splash generate and serve with an image model (install/launcher.py): the
three typed forms, the flags each family refuses, the refusals before an
install, and a running image server, over the fake image engine
(dev/tests/fake_image_engine.py)."""

import contextlib
import fcntl
import io
import json
import os
import signal
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from dev.tests.server import test_image_generation, test_videos
from dev.tests.server_fixtures import (
    console_written,
    keep_stop_signals,
    server_arguments,
)
from install import launcher
from install.families import H3, H3_IMAGE
from server import image_generation, videos
from server import server as api

IMAGE = H3_IMAGE.release
VIDEO = H3.release


def parse_refusal(test, arguments):
    """The message of the command line's refusal by argparse (status 2)."""
    with (
        mock.patch("sys.stderr", io.StringIO()) as error,
        test.assertRaises(SystemExit) as refused,
    ):
        launcher.parse_args(arguments)
    test.assertEqual(refused.exception.code, 2)
    return error.getvalue()


class ImageCommandLineTests(unittest.TestCase):
    """generate with --model naming the image model: no server runs."""

    def setUp(self):
        keep_stop_signals(self)
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.chdir(self.directory))
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", self.directory))
        self.enterContext(mock.patch.object(launcher.paths, "MODELS", self.directory))

    def generate(self, *arguments):
        with (
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(launcher.os, "execve") as execute,
            mock.patch("sys.stderr", io.StringIO()) as stderr,
        ):
            status = launcher.main(["generate", "--port", "1", *arguments])
            console_written()
        return status, install, execute, stderr.getvalue()

    def test_an_image_from_the_prompt_installs_and_executes_one_image(self):
        status, install, execute, _ = self.generate(
            "--model", IMAGE, "--prompt", "a cat", "--out", "cat.png"
        )
        selection = install.call_args.args[0]
        self.assertEqual(selection.repo_id, IMAGE)
        self.assertEqual(execute.call_args.args[1][4:], [
            "server.image_generation", str(selection.link), "--model", IMAGE,
            "--binary", str(launcher.paths.BINARY), "--out", "cat.png",
            "--request", json.dumps({"prompt": "a cat"}),
        ])  # fmt: skip

    def test_an_image_of_a_size_and_seed(self):
        _, _, execute, _ = self.generate(
            "--model", IMAGE, "--prompt", "a cat", "--out", "cat.png",
            "--size", "1536x2688", "--seed", "7", "--min-generation-area", "1024",
        )  # fmt: skip
        request = json.loads(execute.call_args.args[1][-1])
        self.assertEqual(request, {"prompt": "a cat", "size": "1536x2688", "seed": "7",
                                   "min_generation_area": "1024"})  # fmt: skip

    def test_a_size_the_image_program_would_refuse_is_refused_before_installing(self):
        for arguments, message in (
            (["--size", "2048"], "--size 2048: size must be WIDTHxHEIGHT in pixels"),
            (["--size", "16x16"], "--size 16x16: each side must be from 32 to 8192"),
            (["--size", "3100x1000"], "the aspect must be from 1:3 to 3:1"),
            (["--size", "4800x4800"], "a canvas holds at most 20,000,000 pixels"),
            (["--min-generation-area", "100"],
             "--min-generation-area 100: min_generation_area must be an integer in"),
        ):  # fmt: skip
            with self.subTest(arguments=arguments):
                status, install, execute, stderr = self.generate(
                    "--model",
                    IMAGE,
                    "--prompt",
                    "a cat",
                    "--out",
                    "cat.png",
                    *arguments,
                )
                self.assertEqual(status, 1)
                self.assertIn(message, stderr)
                install.assert_not_called()
                execute.assert_not_called()

    def test_the_launcher_refuses_what_the_image_program_refuses_and_no_more(self):
        sizes = ("auto", "2048x2048", "32x32", "31x32", "8192x2731", "8192x2730", "1x1",
                 "4096x4096", "4097x4096", "8000x2700", "02048x2048", "2048X2048",
                 "9000x9000", "100x300", "100x301")  # fmt: skip
        areas = (None, "1024", "1023", "16777216", "16777217", "abc")
        for size in sizes:
            for area in areas:
                fields = {"prompt": "a cat", "size": size}
                if area is not None:
                    fields["min_generation_area"] = area
                try:
                    image_generation.parse_request(fields, (IMAGE,))
                    accepted = True
                except image_generation.APIError:
                    accepted = False
                with self.subTest(size=size, area=area):
                    refusal = launcher._image_size_refusal(size, area)
                    self.assertEqual(refusal is None, accepted, refusal)

    def test_flags_of_the_other_family_are_refused_at_once(self):
        Path("first.png").touch()
        command = ["generate", "--prompt", "a cat"]
        for arguments, message in (
            (["--model", IMAGE, "--out", "cat.png", "--seconds", "5"],
             f"--seconds takes a video model; {IMAGE} makes an image"),
            (["--model", IMAGE, "--out", "cat.png", "--duration", "5"], "--duration takes"),
            (["--model", IMAGE, "--out", "cat.png", "--first-frame", "first.png"],
             "--first-frame takes a video model"),
            (["--model", IMAGE, "--out", "cat.png", "--reference", "first.png"],
             "--reference takes a video model"),
            # The family's refusal comes before those of the clip's inputs.
            (["--model", IMAGE, "--out", "cat.png", *["--reference", "first.png"] * 13],
             "--reference takes a video model"),
            (["--model", IMAGE, "--out", "cat.png", "--reference", "missing.png"],
             "--reference takes a video model"),
            (["--model", IMAGE, "--out", "cat.png", "--last-frame", "first.png"],
             "--last-frame takes a video model"),
            (["--model", IMAGE, "--out", "cat.png", "--preview"], "--preview takes"),
            (["--model", f"{IMAGE}:int8-6", "--out", "cat.png", "--no-audio"],
             "--no-audio takes"),
            (["--model", IMAGE, "--out", "cat.mp4"],
             "--out cat.mp4: an image model writes a PNG; name it such as cat.png"),
            (["--model", IMAGE, "--out", "."],
             "--out . is a directory: name the png, such as image.png"),
            (["--model", VIDEO, "--out", "clip.mp4", "--min-generation-area", "1024"],
             f"--min-generation-area takes an image model, such as {IMAGE}"),
        ):  # fmt: skip
            with self.subTest(arguments=arguments):
                self.assertIn(message, parse_refusal(self, [*command, *arguments]))
        # The video model's command lines are as they were.
        args = launcher.parse_args(
            [*command, "--model", VIDEO, "--out", "clip.mp4", "--seconds", "5"]
        )
        self.assertEqual((args.seconds, args.min_generation_area), ("5", None))

    def test_serve_runs_the_server_on_the_image_models_assembly(self):
        selection = self.directory / "models/MiniMaxAI/MiniMax-H3-Image"
        with (
            mock.patch.object(launcher.socket, "socket"),
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(
                launcher.model_artifacts, "selection_link", return_value=selection
            ),
            mock.patch.object(launcher.os, "execve") as execute,
        ):
            launcher.main(["serve", "--model", IMAGE, "--port", "8002"])
        self.assertEqual(install.call_args.args[0].repo_id, IMAGE)
        served = api.parse_args(server_arguments(execute.call_args.args[1]))
        self.assertEqual(
            (served.model_root, served.model, served.port),
            (str(selection), IMAGE, 8002),
        )


class ImageServerGenerateTests(unittest.TestCase):
    """generate with a splash serve of the image model on its port: the image
    is a request of that server (server/image_generation.py over the fake
    engine)."""

    def setUp(self):
        self.enterContext(mock.patch.dict(os.environ, {"SPLASH_API_KEY": "key"}))
        os.environ.pop("SPLASH_PORT", None)
        keep_stop_signals(self)
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(launcher, "RUNTIME_DIR", self.directory))
        self.enterContext(mock.patch.object(launcher, "POLL_SECONDS", 0.02))

    def serve(self, step_seconds=0.0, hold=False, fail=False):
        self.log = self.directory / "log"
        engine = test_image_generation.engine(self.log, step_seconds, fail, hold)
        self.app = app = image_generation.ImageApp(
            IMAGE, (), engine, test_image_generation.tokenize
        )
        self.addCleanup(app.close)
        self.listen(app, image_generation.handler(api.FrontendHandler), IMAGE)

    def serve_video(self):
        self.log = self.directory / "log"
        variants = {"pika-6": (H3.variants["pika-6"], Path("/models/pika-6"))}
        app = videos.VideoApp(
            VIDEO, (), test_videos.engine(self.log), test_videos.tokenize, variants
        )
        self.addCleanup(app.close)
        self.listen(app, videos.handler(api.FrontendHandler), VIDEO)

    def listen(self, app, handler, model):
        self.server = api.FrontendServer(("127.0.0.1", 0), app, api_key="key")
        self.server.RequestHandlerClass = handler
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.port = self.server.server_port
        # The lock splash serve holds on its port, with its owner record.
        lock = self.enterContext((self.directory / f"serve-{self.port}.lock").open("w"))
        fcntl.flock(lock, fcntl.LOCK_EX)
        json.dump({"pid": os.getpid(), "model": model, "port": self.port}, lock)
        lock.flush()

    def generate(self, *arguments, out="cat.png"):
        with (
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(launcher.os, "execve") as execute,
            mock.patch("sys.stderr", io.StringIO()) as stderr,
        ):
            status = launcher.main([
                "generate", "--port", str(self.port), "--prompt", "a cat",
                "--out", str(self.directory / out), *arguments,
            ])  # fmt: skip
            console_written()
        install.assert_not_called()
        execute.assert_not_called()
        return status, stderr.getvalue()

    def test_the_image_is_a_request_of_the_running_server(self):
        self.serve(step_seconds=0.05)
        status, stderr = self.generate(
            "--size", "64x32", "--seed", "7", "--min-generation-area", "1024"
        )
        self.assertEqual(status, 0, stderr)
        picture = Image.open(self.directory / "cat.png")
        self.assertEqual(
            (picture.size, picture.tobytes()),
            ((64, 32), test_image_generation.SEVEN * 64 * 32),
        )
        (taken,) = test_image_generation.taken(self.log)
        self.assertEqual((taken["size"], taken["seed"]), ("64x32", 7))
        self.assertRegex(stderr, r"Image · denoise · step \d/6 · \d+ s\n")
        self.assertRegex(stderr.splitlines()[-1], r"Image · .*cat.png · 64x32 · 0.0 s$")
        # --model may name the served model.
        self.assertEqual(self.generate("--model", IMAGE, "--size", "64x32")[0], 0)

    def test_a_chinese_prompt_reaches_the_server_intact(self):
        self.serve()
        prompt = "一只猫坐在窗台上，傍晚的阳光"
        status, stderr = self.generate("--prompt", prompt, "--size", "64x32",
                                       "--min-generation-area", "1024")  # fmt: skip
        self.assertEqual(status, 0, stderr)
        (taken,) = test_image_generation.taken(self.log)
        self.assertEqual(taken["tokens"], [ord(c) for c in prompt])

    def test_refusals_of_the_running_image_server(self):
        self.serve(fail=True)
        for arguments, out, status, message in (
            (["--seconds", "5"], "cat.png", 2, f"--seconds takes a video model; {IMAGE}"),
            ([], "cat.mp4", 2, "an image model writes a PNG"),
            (["--model", VIDEO], "cat.mp4", 1, f"Splash serves {IMAGE} on port {self.port}, not {VIDEO}"),
            (["--size", "16x16"], "cat.png", 1, "each side must be from 32 to 8192"),
            (["--size", "64x32"], "cat.png", 1, "the image VAE failed"),
        ):  # fmt: skip
            with self.subTest(arguments=arguments, out=out):
                code, stderr = self.generate(*arguments, out=out)
                self.assertEqual(code, status)
                self.assertIn(message, stderr.splitlines()[-1])
        self.assertEqual(sorted(p.name for p in self.directory.glob("cat*")), [])
        self.assertEqual(list(self.directory.glob("tmp*")), [])

    def test_an_out_directory_is_refused_as_the_servers_models_file(self):
        self.serve()
        out = self.directory / "cat"
        out.mkdir()
        with (
            mock.patch("sys.stderr", io.StringIO()) as stderr,
            self.assertRaises(SystemExit) as refused,
        ):
            launcher.main(
                [
                    "generate",
                    "--port",
                    str(self.port),
                    "--prompt",
                    "a cat",
                    "--out",
                    str(out),
                ]
            )
        self.assertEqual(refused.exception.code, 2)
        self.assertIn(
            f"--out {out} is a directory: name the png, such as {out / 'image.png'}",
            stderr.getvalue(),
        )
        self.assertEqual(test_image_generation.taken(self.log), [])

    def test_a_video_server_refuses_the_image_model_and_its_flags(self):
        self.serve_video()
        code, stderr = self.generate("--model", IMAGE)
        self.assertEqual(code, 1)
        self.assertIn(f"Splash serves {VIDEO} on port {self.port}, not {IMAGE}", stderr)
        code, stderr = self.generate("--min-generation-area", "1024", out="clip.mp4")
        self.assertEqual(code, 2)
        self.assertIn("--min-generation-area takes an image model", stderr)
        self.assertEqual(test_videos.taken(self.log), [])

    def test_an_image_server_still_starting_is_refused(self):
        self.serve()
        with mock.patch.object(launcher, "_request_json", return_value=None):
            code, stderr = self.generate("--model", IMAGE)
        self.assertEqual(code, 1)
        self.assertIn(f"Splash is starting on port {self.port} (PID", stderr)

    def test_a_stop_closes_the_request_which_cancels_it(self):
        self.serve(hold=True)
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM)).start()
        code, stderr = self.generate("--size", "64x32", "--min-generation-area", "1024")
        self.assertEqual(code, 143)
        self.assertIn("Image · cancelling at the next step", stderr)
        test_image_generation.ImageServerTest.wait_for(
            None, lambda: len(test_image_generation.taken(self.log)) == 2
        )
        self.assertEqual(
            [next(iter(record)) for record in test_image_generation.taken(self.log)],
            ["request", "cancel"],
        )
        self.assertFalse((self.directory / "cat.png").exists())

    def test_a_refused_progress_poll_ends_the_request_with_its_error(self):
        self.serve(hold=True)
        ask = launcher._request_json

        def refused(path, *arguments, **options):
            if path == "/status":
                raise launcher.LauncherError(
                    "Splash authentication failed; set SPLASH_API_KEY to the server's key"
                )
            return ask(path, *arguments, **options)

        uncaught = []
        with (
            mock.patch.object(launcher, "_request_json", refused),
            mock.patch.object(threading, "excepthook", uncaught.append),
        ):
            code, stderr = self.generate(
                "--size", "64x32", "--min-generation-area", "1024"
            )
        self.assertEqual(code, 1)
        self.assertEqual(
            stderr.splitlines()[-1],
            f"error: Splash serves {IMAGE} on port {self.port}: Splash "
            "authentication failed; set SPLASH_API_KEY to the server's key",
        )
        self.assertNotIn("Traceback", stderr)
        self.assertEqual(uncaught, [])
        test_image_generation.ImageServerTest.wait_for(
            None, lambda: len(test_image_generation.taken(self.log)) == 2
        )
        self.assertEqual(
            [next(iter(record)) for record in test_image_generation.taken(self.log)],
            ["request", "cancel"],
        )
        self.assertFalse((self.directory / "cat.png").exists())
        self.assertEqual(signal.getsignal(launcher.PROGRESS_SIGNAL), signal.SIG_DFL)


if __name__ == "__main__":
    unittest.main()
