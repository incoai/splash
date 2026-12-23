"""`splash create`: the server of its page, from the launcher's start to its end."""

import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from dev.tests.install.test_comfyui import LAUNCHER, first_port
from install import launcher


class CreateTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory(prefix="splash "))
        self.root = Path(temporary).resolve()
        self.runtime, self.port = self.root / "runtime", first_port()
        self.runtime.mkdir()
        # A browser that writes down what it opens.
        self.opened = self.root / "opened"
        browser = self.root / "browser"
        browser.write_text(f"#!/bin/sh\necho \"$1\" >> '{self.opened}'\n")
        browser.chmod(0o755)
        self.environment = {
            name: value
            for name, value in os.environ.items()
            if not name.startswith(("SPLASH_", "PYTHON"))
        } | {
            "HOME": str(self.root),
            "FIRST_PORT": str(self.port),
            "SPLASH_DATA_DIR": str(self.root / "data"),
            # One that is killed as a test ends leaves its folder there.
            "TMPDIR": str(self.root),
            "PYTHONPATH": str(launcher.ROOT),
            "BROWSER": f"'{browser}' %s",
        }

    def start(self, *arguments):
        program = subprocess.Popen(
            [sys.executable, "-c", LAUNCHER, str(self.runtime), "checkout", "create"]
            + [*arguments],
            env=self.environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        self.addCleanup(program.wait)
        self.addCleanup(program.kill)
        for stream in (program.stdout, program.stderr):
            self.addCleanup(stream.close)
        return program

    def serving(self, *arguments):
        """The program once it serves its page, and what it said until then."""
        program, said = self.start(*arguments), []
        while not said or "Ctrl+C ends it" not in said[-1]:
            line = program.stdout.readline()
            self.assertTrue(line, said)
            said.append(line)
        return program, "".join(said)

    def ended(self, *arguments):
        """The status of a start that ends by itself, and what it said."""
        program = self.start(*arguments)
        said, error = program.communicate(timeout=30)
        self.assertNotIn("Traceback", error)
        return program.returncode, said + error

    def pages(self, number):
        """The pages the browser was given, once there are so many."""
        end = time.monotonic() + 30
        while time.monotonic() < end:
            if self.opened.exists():
                pages = self.opened.read_text().splitlines()
                if len(pages) >= number:
                    return pages
            time.sleep(0.01)
        self.fail("no page was opened")

    def test_it_serves_its_page_without_any_model_until_ctrl_c(self):
        program, said = self.serving()
        self.assertIn("No model for images or videos is installed yet", said)
        # The launcher's place is the server's.
        port = json.loads((self.runtime / "create.lock").read_text())["port"]
        url = f"http://127.0.0.1:{port}"
        self.assertIn(f"{url} opens in your browser", said)
        self.assertEqual(self.pages(1), [url])
        with urllib.request.urlopen(url, timeout=30) as page:
            self.assertIn(b"<title>Splash Create</title>", page.read())
        with (self.runtime / "serve.lock").open("a+") as upgrade:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(upgrade, fcntl.LOCK_EX | fcntl.LOCK_NB)

        # A second start shows the page that is there.
        status, said = self.ended()
        self.assertEqual(status, 0, said)
        self.assertIn(f"The page is open already, at {url}", said)
        self.assertEqual(self.pages(2), [url] * 2)
        self.assertEqual(self.ended("--no-browser")[0], 0)
        self.assertEqual(self.ended("--model", "Comfy-Org/Z-Image-Turbo")[0], 0)
        asked = f"{url}/#model=Comfy-Org%2FZ-Image-Turbo"
        self.assertEqual(self.pages(3), [url, url, asked])

        os.killpg(program.pid, signal.SIGINT)
        said, error = program.communicate(timeout=30)
        self.assertEqual((program.returncode, said, error), (0, "", ""))
        self.assertEqual([*self.root.glob("splash-generation-*")], [])
        self.assertEqual(self.pages(3), [url, url, asked])

    def test_it_opens_on_the_model_that_is_named(self):
        self.serving("--model", "Comfy-Org/Qwen-Image-2.1:Turbo")
        [page] = self.pages(1)
        self.assertTrue(page.endswith("/#model=Comfy-Org%2FQwen-Image-2.1%3ATurbo"))

    def test_it_ends_with_its_terminal_or_a_stop(self):
        for number in (signal.SIGHUP, signal.SIGTERM):
            with self.subTest(signal=number):
                program, said = self.serving("--no-browser")
                self.assertNotIn("your browser", said)
                program.send_signal(number)
                self.assertEqual(program.wait(timeout=30), 0)
        self.assertFalse(self.opened.exists())

    def test_a_port_that_is_taken(self):
        with socket.create_server(("127.0.0.1", 0)) as other:
            port = other.getsockname()[1]
            status, said = self.ended("--port", str(port), "--no-browser")
        self.assertEqual(status, 1)
        self.assertIn(f"another program has port {port}", said)
        with socket.create_server(("127.0.0.1", self.port)):
            self.serving("--no-browser")
        port = json.loads((self.runtime / "create.lock").read_text())["port"]
        self.assertGreater(port, self.port)

    def test_one_that_does_not_answer_yet_is_being_opened(self):
        with (self.runtime / "create.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            status, said = self.ended()
        self.assertEqual(status, 1)
        self.assertIn("is opening this page already", said)
        self.assertFalse(self.opened.exists())


if __name__ == "__main__":
    unittest.main()
