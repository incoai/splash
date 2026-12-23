import _thread
import contextlib
import errno
import fcntl
import hashlib
import inspect
import io
import json
import logging
import os
import shutil
import signal
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import httpx

from dev.tests.server_fixtures import keep_stop_signals
from install import hub, models
from server import serve_options

REPO = "owner/model"
COMMIT = "c" * 40
# The repository's files: config.json is in the Hub cache before each test.
FILES = {
    "config.json": b"{}",
    "model-1.safetensors": b"1" * 300,
    "model-2.safetensors": b"2" * 200,
}
WEIGHTS = {"model-1.safetensors", "model-2.safetensors"}
# The bytes huggingface_hub appends to a partial file at a time, here.
CHUNK = 100


def blob(name):
    return hashlib.sha256(FILES[name]).hexdigest()


class Stdout(io.StringIO):
    """stdout recording each write, and each flush as None."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def write(self, text):
        self.calls.append(text)
        return super().write(text)

    def flush(self):
        self.calls.append(None)
        super().flush()


class DownloadTest(unittest.TestCase):
    """Repository.download into the Hub cache as huggingface_hub fills it:
    each blob written to a partial file of its own, then renamed. The
    partial files a killed download left, and the progress it reports."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name) / "hub"
        repository = self.cache / hub.folder_name(REPO)
        self.blobs = repository / "blobs"
        self.blobs.mkdir(parents=True)
        (self.blobs / blob("config.json")).write_bytes(FILES["config.json"])
        self.locks = self.cache / ".locks" / repository.name
        self.snapshot = repository / "snapshots" / COMMIT
        self.stdout = Stdout()
        self.downloads = []
        # How many files each start of a download fetches at a time.
        self.workers = []
        self.done = 0
        # What keeps the Mac awake.
        self.awake = mock.MagicMock()
        # Called with the bytes downloaded so far after each chunk.
        self.after_chunk = lambda done: None
        # Whether files come as Xet brings them: chunks counted on the network
        # bar as they arrive, the file written whole once all have; and the
        # bytes each chunk costs the network beyond its own.
        self.xet = False
        self.overhead = 0
        # As report_json_progress has them, the bars draw nothing.
        from huggingface_hub.utils import disable_progress_bars, enable_progress_bars

        disable_progress_bars()
        self.addCleanup(enable_progress_bars)
        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            # Downloads use Xet, and one that fails turns it off.
            ("huggingface_hub.constants.HF_HUB_DISABLE_XET", False),
            ("huggingface_hub.snapshot_download", self.snapshot_download),
            ("install.hub.ThreadPoolExecutor", self.pool),
            ("install.hub.subprocess.Popen", self.awake),
            ("install.hub.PROGRESS_INTERVAL", 0.001),
        ):
            patch = mock.patch(name, replacement)
            patch.start()
            self.addCleanup(patch.stop)

    def pool(self, workers):
        self.workers.append(workers)
        self.done = 0
        return ThreadPoolExecutor(workers)

    def snapshot_download(
        self, repo_id, *, revision, allow_patterns, max_workers, tqdm_class=None
    ):
        """Each file's blob, appended to <blob>.<random>.incomplete a chunk at
        a time, then renamed, and linked from the snapshot; or, with xet, its
        chunks counted on the network bar, then the file written whole."""
        from huggingface_hub.utils import tqdm
        from huggingface_hub.utils.tqdm import _create_progress_bar

        self.assertEqual(max_workers, 1)
        # Without a class of ours it draws bars of its own, one for each call.
        self.assertIsNotNone(tqdm_class)
        self.downloads += allow_patterns
        # As huggingface_hub makes it, with the caller's class.
        network = _create_progress_bar(
            cls=tqdm_class or tqdm,
            log_level=logging.WARNING,
            name=hub.NETWORK_BAR,
            total=0,
            unit="B",
        )
        for name in allow_patterns:
            target = self.blobs / blob(name)
            if not target.exists():
                partial = self.blobs / f"{blob(name)}.0123abcd.incomplete"
                with partial.open("wb") as file:
                    for start in range(0, len(FILES[name]), CHUNK):
                        if self.xet:
                            network.update(CHUNK + self.overhead)
                        else:
                            file.write(FILES[name][start : start + CHUNK])
                            file.flush()
                        self.done += CHUNK
                        self.after_chunk(self.done)
                    if self.xet:
                        file.write(FILES[name])
                partial.rename(target)
            self.snapshot.mkdir(parents=True, exist_ok=True)
            if not (self.snapshot / name).is_symlink():
                (self.snapshot / name).symlink_to(target)
        return str(self.snapshot)

    @staticmethod
    def repository(listed=None):
        """REPO at COMMIT as the Hub lists it, listed giving some files'
        bytes in place of their contents'."""
        listed = listed or {}
        return hub.Repository(
            REPO,
            COMMIT,
            set(FILES),
            sizes={
                name: (listed.get(name, len(content)), blob(name))
                for name, content in FILES.items()
            },
        )

    def download(self, names=WEIGHTS, *, json_progress=True, listed=None, within=None):
        with (
            mock.patch.object(hub, "json_progress", json_progress),
            contextlib.redirect_stdout(self.stdout),
        ):
            return self.repository(listed).download(names, within=within)

    def events(self):
        return [
            json.loads(line)
            for line in self.stdout.getvalue().splitlines()
            if line.startswith("{")
        ]

    def wait_for_report(self, done):
        deadline = time.monotonic() + 10
        while done not in [event["done"] for event in self.events()]:
            self.assertLess(time.monotonic(), deadline, f"{done} was not reported")
            time.sleep(0.001)

    def test_a_download_reports_the_bytes_of_the_blobs_it_fetches(self):
        # The blob the cache has, config.json's 2 bytes, counts as done.
        self.after_chunk = lambda done: self.wait_for_report(2 + done)
        paths = self.download(WEIGHTS | {"config.json"})
        self.assertEqual(paths["config.json"], self.snapshot / "config.json")
        events = self.events()
        self.assertEqual(
            events[0], {"event": "download", "repo": REPO, "done": 2, "total": 502}
        )
        self.assertEqual({event["total"] for event in events}, {502})
        dones = [event["done"] for event in events]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {2, 102, 202, 302, 402, 502})
        self.assertEqual(dones[-1], 502)
        # Each event is one write of its whole line, flushed at once.
        for index, call in enumerate(self.stdout.calls):
            if call and call.startswith("{"):
                self.assertTrue(call.endswith("}\n"), call)
                self.assertIsNone(self.stdout.calls[index + 1])
        # Beside the line people read, unchanged.
        self.assertIn(
            f"Fetching 2 file(s), 0.00 GB, from {REPO}@{'c' * 12}; "
            "cached files are reused.\n",
            self.stdout.getvalue(),
        )

    def test_a_download_started_again_goes_on_from_the_files_finished(self):
        """A download cancelled or cut off kept the files it finished, whose
        bytes count as done from the first report on; a file it was writing
        was left partial, which is removed and fetched from its start."""
        self.blobs.joinpath(blob("model-1.safetensors")).write_bytes(
            FILES["model-1.safetensors"]
        )
        partial = self.blobs / f"{blob('model-2.safetensors')}.dead1234.incomplete"
        partial.write_bytes(FILES["model-2.safetensors"][:CHUNK])
        self.after_chunk = lambda done: self.wait_for_report(300 + done)
        self.download()
        events = self.events()
        self.assertEqual(
            events[0], {"event": "download", "repo": REPO, "done": 300, "total": 500}
        )
        dones = [event["done"] for event in events]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {300, 400, 500})
        self.assertFalse(partial.exists())
        self.assertIn("Fetching 1 file(s)", self.stdout.getvalue())

    def test_a_xet_download_reports_the_bytes_the_network_brought(self):
        # The folder holds nothing of a file until all its chunks have come.
        self.xet = True
        self.after_chunk = self.wait_for_report
        self.download()
        dones = [event["done"] for event in self.events()]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(set(dones), {0, 100, 200, 300, 400, 500})

    def test_network_bytes_beyond_the_files_count_no_more_than_the_total(self):
        self.xet, self.overhead = True, 60
        self.after_chunk = lambda done: done < 500 or self.wait_for_report(500)
        self.download()
        dones = [event["done"] for event in self.events()]
        self.assertEqual(dones, sorted(dones))
        self.assertEqual(max(dones), 500)
        self.assertEqual(dones[-2:], [500, 500])

    def test_the_pinned_huggingface_hub_names_its_network_bar_so(self):
        from huggingface_hub import _snapshot_download

        self.assertIn(
            f'name="{hub.NETWORK_BAR}"', inspect.getsource(_snapshot_download)
        )

    def test_a_successful_download_reports_its_completion(self):
        # Measured too seldom to report, the download still reports its end.
        with mock.patch.object(hub, "PROGRESS_INTERVAL", 3600):
            self.download()
        self.assertEqual([event["done"] for event in self.events()], [0, 500])

    def test_progress_is_reported_only_when_asked(self):
        self.download(json_progress=False)
        self.assertEqual(self.events(), [])
        self.assertIn("Fetching 2 file(s)", self.stdout.getvalue())

    def test_the_console_counts_a_download_in_bytes(self):
        """Not huggingface_hub's bar, which counts files (0/2 for a minute
        of an 8 GB download): a log gets a line at each tenth of the bytes,
        a terminal one line rewritten. The 8 GB are the listing's alone, so
        the room check is given a volume with room for them, whatever the
        disk the test runs on has free."""
        listed = {name: 4 * 10**9 for name in WEIGHTS}
        for terminal in (False, True):
            self.stdout = Stdout()
            self.stdout.isatty = lambda terminal=terminal: terminal
            with (
                self.subTest(terminal=terminal),
                mock.patch.object(hub, "_available_bytes", lambda path: 10**12),
            ):
                shutil.rmtree(self.snapshot, ignore_errors=True)
                for name in WEIGHTS:
                    self.blobs.joinpath(blob(name)).unlink(missing_ok=True)
                self.download(json_progress=False, listed=listed)
                written = self.stdout.getvalue().partition("reused.\n")[2]
                self.assertTrue(
                    written.endswith(
                        f"Downloading {REPO}: 8.00 of 8.00 GB (100%)"
                        + ("\x1b[K\n" if terminal else "\n")
                    ),
                    written,
                )
                if terminal:
                    self.assertEqual(written.count("\n"), 1)
                    self.assertTrue(written.startswith("\r"))
                else:
                    lines = written.splitlines()
                    self.assertEqual(
                        lines[0], f"Downloading {REPO}: 0.00 of 8.00 GB (0%)"
                    )
                    self.assertLessEqual(len(lines), 11)

    def test_a_part_of_a_larger_download_is_reported_as_part_of_it(self):
        # On top of the bytes its other parts have.
        self.download(within=("owner/whole", 1000, 2000))
        events = self.events()
        self.assertEqual({event["repo"] for event in events}, {"owner/whole"})
        self.assertEqual({event["total"] for event in events}, {2000})
        self.assertEqual((events[0]["done"], events[-1]["done"]), (1000, 1500))

    def test_each_part_of_a_download_ends_the_terminals_line(self):
        self.stdout.isatty = lambda: True
        self.download(json_progress=False, within=("owner/whole", 0, 2000))
        written = self.stdout.getvalue().partition("reused.\n")[2]
        self.assertTrue(written.endswith("(25%)\x1b[K\n"), written)
        self.assertEqual(written.count("\n"), 1, written)

    def test_a_failed_download_ends_the_terminals_line(self):
        self.stdout.isatty = lambda: True
        self.after_chunk = lambda done: (_ for _ in ()).throw(OSError("cut"))
        with self.assertRaises(OSError):
            self.download(json_progress=False)
        written = self.stdout.getvalue().partition("reused.\n")[2]
        self.assertTrue(written.startswith("\r"), written)
        self.assertTrue(written.endswith("\n"), written)
        self.assertEqual(written.count("\n"), 1, written)

    def test_a_log_gets_a_line_when_its_next_tenth_is_long_in_coming(self):
        # 65 GB at 10 MB/s reaches a tenth every eleven minutes.
        total = 65 * 10**9
        progress = hub._ConsoleProgress()
        with (
            contextlib.redirect_stdout(self.stdout),
            mock.patch.object(hub.time, "monotonic") as clock,
        ):
            for seconds in range(0, 121, 10):
                clock.return_value = 1000 + seconds
                progress(REPO, seconds * 10**7, total)
        lines = self.stdout.getvalue().splitlines()
        self.assertEqual(
            [line.rpartition(": ")[2] for line in lines],
            [
                "0.00 of 65.00 GB (0%)",
                "0.30 of 65.00 GB (0%)",
                "0.60 of 65.00 GB (0%)",
                "0.90 of 65.00 GB (1%)",
                "1.20 of 65.00 GB (1%)",
            ],
        )

    def test_a_download_of_cached_blobs_reports_nothing(self):
        self.download({"config.json"})
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertEqual(self.downloads, ["config.json"])

    def test_a_download_the_cache_volume_has_no_room_for_is_refused(self):
        """Measured on the Hub cache's own volume, before anything is
        fetched, so the disk is never filled; a model's first download, whose
        folder is not there yet, measures the folder it goes in."""
        shutil.rmtree(self.blobs.parent)
        with (
            mock.patch.object(
                hub, "_available_bytes", wraps=hub._available_bytes
            ) as measured,
            self.assertRaises(hub.models.ModelError),
        ):
            self.download(listed={"model-1.safetensors": 1 << 60})
        volume = measured.call_args.args[0]
        self.assertIn(self.cache, [volume, *volume.parents])
        self.assertEqual(self.downloads, [])
        self.assertEqual(self.events(), [])
        self.blobs.mkdir(parents=True)
        with (
            mock.patch.object(hub, "_available_bytes", lambda path: 499),
            self.assertRaisesRegex(
                hub.models.ModelError, "needs 0.00 GB and 0.00 GB is available"
            ),
        ):
            self.download()
        self.assertEqual(self.downloads, [])
        with mock.patch.object(hub, "_available_bytes", lambda path: 500):
            self.download()
        self.assertEqual(self.downloads, sorted(WEIGHTS))

    def test_what_another_process_has_of_a_file_takes_no_more_room(self):
        """It is downloading that file, which this one waits for."""
        held = blob("model-1.safetensors")
        partial = self.blobs / f"{held}.feedface.incomplete"
        partial.write_bytes(b"1" * 200)
        self.locks.mkdir(parents=True)
        lock = os.open(self.locks / f"{held}.lock", os.O_CREAT)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Of the 300 bytes of the one, and the 200 of the other.
        with (
            mock.patch.object(hub, "_available_bytes", lambda path: 299),
            self.assertRaises(models.ModelError) as refused,
        ):
            self.download()
        self.assertEqual(refused.exception.details, {"needed": 300, "available": 299})
        with mock.patch.object(hub, "_available_bytes", lambda path: 300):
            self.download()
        # A killed download's is removed, and its room needed again.
        fcntl.flock(lock, fcntl.LOCK_UN)
        for name in WEIGHTS:
            (self.blobs / blob(name)).unlink()
            (self.snapshot / name).unlink()
        with (
            mock.patch.object(hub, "_available_bytes", lambda path: 499),
            self.assertRaises(models.ModelError) as refused,
        ):
            self.download()
        self.assertEqual(refused.exception.details["needed"], 500)

    def test_a_failed_download_reports_no_completion(self):
        def fail(done):
            self.wait_for_report(done)
            raise OSError("connection reset")

        self.after_chunk = fail
        threads = set(threading.enumerate())
        with self.assertRaisesRegex(OSError, "connection reset"):
            self.download()
        self.assertEqual([event["done"] for event in self.events()], [0, 100])
        # The measuring thread is stopped.
        self.assertEqual(set(threading.enumerate()), threads)

    def test_the_download_thread_returns_or_raises_to_the_caller(self):
        downloading = []
        error = OSError("connection reset")

        def fail(done):
            downloading.append(threading.current_thread())
            raise error

        self.after_chunk = fail
        with self.assertRaises(OSError) as raised:
            self.download()
        self.assertIs(raised.exception, error)
        self.after_chunk = lambda done: downloading.append(threading.current_thread())
        self.assertEqual(
            self.download(), {name: self.snapshot / name for name in WEIGHTS}
        )
        self.assertNotIn(threading.current_thread(), downloading)

    def test_xet_downloads_one_file_at_a_time_and_https_four(self):
        # hf_xet fetches each file over many connections of its own.
        self.download()
        from huggingface_hub import constants

        (self.blobs / blob("model-1.safetensors")).unlink()
        with mock.patch.object(constants, "HF_HUB_DISABLE_XET", True):
            self.download()
        self.assertEqual(self.workers, [1, 4])

    def test_a_failed_xet_download_starts_again_over_https(self):
        from huggingface_hub import constants

        # hf_xet's partial file of the file it was fetching when refused.
        left = self.blobs / f"{blob('model-2.safetensors')}.cafef00d.incomplete"
        again = []

        def refuse(done):
            if len(self.workers) == 2:
                again.append(left.exists())
            elif done > len(FILES["model-1.safetensors"]):
                left.write_bytes(b"2" * CHUNK)
                raise RuntimeError(
                    "Task error: File reconstruction error: CAS Client Error: "
                    "HTTP status client error (429 Too Many Requests)"
                )

        self.after_chunk = refuse
        self.assertEqual(
            self.download(), {name: self.snapshot / name for name in WEIGHTS}
        )
        # Over HTTPS, four files at a time, without the partial file: only
        # model-2's two chunks, model-1 being finished under Xet.
        self.assertEqual(self.workers, [1, 4])
        self.assertEqual(again, [False, False])
        self.assertTrue(constants.HF_HUB_DISABLE_XET)
        self.assertIn(
            f"Xet download from {REPO} failed (Task error: File reconstruction "
            "error: CAS Client Error: HTTP status client error (429 Too Many "
            "Requests)); downloading over HTTPS.",
            self.stdout.getvalue(),
        )
        self.assertEqual(self.events()[-1]["done"], self.events()[-1]["total"])

    def test_the_mac_stays_awake_for_a_download_alone(self):
        self.download()
        command = ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
        self.awake.assert_called_once()
        self.assertEqual(self.awake.call_args.args, (command,))
        self.awake.return_value.__enter__.return_value.terminate.assert_called_once()
        self.awake.reset_mock()
        self.download()  # all of it is here
        self.awake.assert_not_called()

    def test_what_fails_one_file_is_told_before_the_others_are_fetched(self):
        """As where the network goes: of several files in one call, huggingface_hub
        fetches the next one whole first."""
        from huggingface_hub import constants

        def refuse(done):
            raise httpx.ConnectError("no route")

        self.after_chunk = refuse
        with self.assertRaises(httpx.ConnectError):
            self.download()
        self.assertEqual(self.downloads, sorted(WEIGHTS)[:1])
        self.assertFalse(constants.HF_HUB_DISABLE_XET)

    def test_a_failed_https_download_is_not_started_again(self):
        from huggingface_hub import constants

        def refuse(done):
            raise RuntimeError("refused")

        self.after_chunk = refuse
        with (
            mock.patch.object(constants, "HF_HUB_DISABLE_XET", True),
            self.assertRaisesRegex(RuntimeError, "refused"),
        ):
            self.download()
        self.assertEqual(self.workers, [4])

    def test_ctrl_c_stops_the_wait_for_a_download_at_once(self):
        # Interrupted, huggingface_hub would first wait for each thread of its
        # pool to finish its file; this download goes on until released.
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        downloading, interrupted = [], []

        def snapshot_download(repo_id, **options):
            downloading.append(threading.current_thread())
            started.set()
            release.wait(60)
            return str(self.snapshot)

        def interrupt():
            started.wait()
            interrupted.append(time.monotonic())
            _thread.interrupt_main()

        # A test run as a background job inherits SIGINT ignored, which
        # interrupt_main would not raise.
        self.addCleanup(signal.signal, signal.SIGINT, signal.getsignal(signal.SIGINT))
        signal.signal(signal.SIGINT, signal.default_int_handler)
        threads = set(threading.enumerate())
        interrupter = threading.Thread(target=interrupt)
        interrupter.start()
        with (
            mock.patch("huggingface_hub.snapshot_download", snapshot_download),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.download()
        self.assertLess(time.monotonic() - interrupted[0], 2)
        interrupter.join()
        # Only the download goes on: the measuring thread is stopped, and the
        # download reports no completion.
        self.assertLessEqual(set(downloading), set(threading.enumerate()) - threads)
        self.assertEqual([event["done"] for event in self.events()], [0])
        release.set()
        downloading[0].join()

    def test_a_reader_that_has_gone_ends_the_download(self):
        """Not only its reports, for the rest of 50 GB."""
        keep_stop_signals(self)
        models.take_stop_signals()
        reader, writer = os.pipe()
        output = io.TextIOWrapper(open(writer, "wb", 0), write_through=True)
        self.addCleanup(output.close)
        stopped, ended, chunks = threading.Event(), threading.Event(), []

        def snapshot_download(*arguments, **options):
            try:
                return self.snapshot_download(*arguments, **options)
            finally:
                ended.set()

        def after_chunk(done):
            chunks.append(done)
            if done == CHUNK:
                os.close(reader)
            stopped.wait(10)

        self.after_chunk = after_chunk
        with (
            mock.patch("huggingface_hub.snapshot_download", snapshot_download),
            mock.patch.object(hub, "json_output", output),
            self.assertRaises(models.Stopped),
        ):
            self.download()
        self.assertEqual(chunks, [CHUNK])
        # The download writes on, in the folder removed after the test. Its
        # thread is not joined: before Python 3.13 a join the signal's
        # exception interrupts takes the thread for ended.
        stopped.set()
        self.assertTrue(ended.wait(10))
        self.assertEqual(len(self.downloads), 1)  # and no other file is begun

    def test_partial_files_a_killed_download_left_are_removed(self):
        killed = self.blobs / f"{blob('model-1.safetensors')}.deadbeef.incomplete"
        killed.write_bytes(b"1" * 150)
        # Of a blob this download does not fetch, as a cancelled download of
        # another file of the repository leaves.
        other = self.blobs / f"{'e' * 64}.deadbeef.incomplete"
        other.write_bytes(b"e")
        self.after_chunk = lambda done: self.assertFalse(killed.exists())
        self.download()
        self.assertFalse(killed.exists())
        self.assertFalse(other.exists())

    def test_a_partial_file_whose_download_holds_its_lock_is_kept(self):
        # Other processes downloading a blob this download fetches and one it
        # does not, as huggingface_hub locks them.
        self.locks.mkdir(parents=True)
        live, locks = [], []
        for held in (blob("model-1.safetensors"), "e" * 64):
            live.append(self.blobs / f"{held}.feedface.incomplete")
            live[-1].write_bytes(b"1" * 150)
            locks.append(os.open(self.locks / f"{held}.lock", os.O_CREAT))
            self.addCleanup(os.close, locks[-1])
            fcntl.flock(locks[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.download()
        self.assertEqual([path.exists() for path in live], [True, True])
        # Once those downloads end, a later one removes their partial files.
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_UN)
        for name in WEIGHTS:
            (self.blobs / blob(name)).unlink()
            (self.snapshot / name).unlink()
        self.download()
        self.assertEqual([path.exists() for path in live], [False, False])


class PinTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        self.installation = self.root / "models" / "model"

    def snapshot(self, cache, commit):
        return cache / hub.folder_name(REPO) / "snapshots" / commit

    def test_retiring_keeps_the_new_pin_however_its_cache_is_spelled(self):
        """The assembly a new one replaces may name the same Hub cache by
        another path, here a symbolic link to it."""
        alias = self.root / "alias"
        alias.symlink_to(self.cache)
        old = hub.pin(self.snapshot(self.cache, "b" * 40), REPO, self.installation)
        new = hub.pin(self.snapshot(self.cache, COMMIT), REPO, self.installation)
        hub.retire_other_pins(
            [new], [hub.pinned(self.snapshot(alias, "b" * 40), self.installation)]
        )
        self.assertEqual([old.exists(), new.exists()], [False, True])

    def test_retiring_removes_a_pin_name_that_links_nothing(self):
        """A symbolic link named like a pin is not the new pin, even when the
        file it named is gone."""
        new = hub.pin(self.snapshot(self.cache, COMMIT), REPO, self.installation)
        dangling = new.parent / ("b" * 40)
        dangling.symlink_to(self.root / "removed")
        hub.retire_other_pins([new])
        self.assertEqual([os.path.lexists(dangling), new.exists()], [False, True])

    def test_another_spelling_pins_as_its_link_does_while_its_folder_changes(self):
        """A folder of the link's path can list a file another process
        removes before it is looked at, as the temporary folder a test's
        models root is made in does: the owner by another spelling of the
        link is still the link's own."""
        self.installation.parent.mkdir(parents=True)
        self.installation.symlink_to(self.cache)
        other = self.installation.with_name(self.installation.name.upper())
        if not os.path.lexists(other):
            self.skipTest("the file system tells these spellings apart")
        owner = hub.pin_owner(self.installation)
        listing = os.listdir
        with mock.patch("os.listdir", lambda folder: ["gone", *listing(folder)]):
            self.assertEqual(hub.pin_owner(other), owner)


class FailureKindTest(unittest.TestCase):
    def test_hub_failures_carry_their_kind(self):
        """A Hub, network or disk failure says which, as the app words it:
        a connection that dropped during the download, and a disk that
        filled after the room check, by the error, not its text. A gated
        repository exists, though huggingface_hub refuses it as a
        RepositoryNotFoundError, and a revision or file the Hub lacks is not
        a missing repository: the message names it."""
        import httpx
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RemoteEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        request = httpx.Request("GET", f"https://huggingface.co/api/models/{REPO}")

        def refused(status, kind=HfHubHTTPError):
            return kind("refused", response=httpx.Response(status, request=request))

        for error, kind in (
            (refused(401, RepositoryNotFoundError), "not_found"),
            (refused(404, RepositoryNotFoundError), "not_found"),
            (refused(401, GatedRepoError), "gated"),
            (refused(403, GatedRepoError), "gated"),
            (refused(404, RevisionNotFoundError), None),
            (refused(404, RemoteEntryNotFoundError), None),
            (refused(404), None),
            (refused(401), "auth"),
            (refused(403), "auth"),
            (httpx.ConnectError("no route", request=request), "offline"),
            (httpx.ReadTimeout("slow", request=request), "offline"),
            (httpx.ReadError("connection reset", request=request), "interrupted"),
            (httpx.RemoteProtocolError("peer closed", request=request), "interrupted"),
            (OSError(errno.ENOSPC, "No space left on device"), "disk"),
            (OSError(errno.EDQUOT, "Disc quota exceeded"), "disk"),
            (OSError(errno.EACCES, "Permission denied"), None),
            (refused(500), None),
        ):
            with self.subTest(error=error):
                with self.assertRaises(hub.models.ModelError) as caught:
                    with hub.as_model_errors(f"cannot install {REPO}"):
                        raise error
                self.assertEqual(caught.exception.kind, kind)
                self.assertTrue(str(caught.exception).startswith("cannot install"))

    def test_a_refusal_says_whether_an_account_was_signed_in(self):
        import httpx
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

        url = f"https://huggingface.co/{REPO}/resolve/main/model.safetensors"
        page = {"page": f"https://huggingface.co/{REPO}"}
        for kind, status, given, details in (
            (GatedRepoError, 401, None, {"signed_in": False, **page}),
            (GatedRepoError, 403, "token", {"signed_in": True, **page}),
            (HfHubHTTPError, 401, "token", {"signed_in": True}),
            (HfHubHTTPError, 500, "token", None),
        ):
            response = httpx.Response(status, request=httpx.Request("HEAD", url))
            with (
                self.subTest(kind=kind, status=status),
                mock.patch.object(hub, "token", lambda given=given: given),
                self.assertRaises(hub.models.ModelError) as caught,
                hub.as_model_errors(f"cannot install {REPO}"),
            ):
                raise kind("refused", response=response)
            expected = {"status": status, **details} if details else {}
            self.assertEqual(caught.exception.details, expected)
            self.assertNotIn("token", str(caught.exception.details.values()))
        # The license is accepted on Hugging Face, whatever refused it.
        mirror = httpx.Request("HEAD", url.replace("huggingface.co", "hub.example"))
        refused = GatedRepoError("", response=httpx.Response(401, request=mirror))
        self.assertEqual(hub.failure_details(refused)["page"], page["page"])


class LoopAdapterTest(unittest.TestCase):
    def test_a_hub_loop_adapter_serves_from_its_files_in_the_hub_cache(self):
        names = [f"mlx/default_t2/{name}" for name in serve_options.LOOP_ADAPTER_FILES]
        cached = Path("/cache/snapshots/abc")
        with mock.patch("install.hub.Repository.resolve") as resolve:
            resolve.return_value.download.return_value = {
                name: cached / name for name in names
            }
            folder = hub.loop_adapter_folder(
                serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")
            )
        resolve.assert_called_once_with("owner/looped")
        resolve.return_value.download.assert_called_once_with(names)
        self.assertEqual(folder, cached / "mlx/default_t2")
        # A local folder serves as it is.
        local = Path("/adapters/looped")
        self.assertEqual(hub.loop_adapter_folder(local), local)
        self.assertEqual(hub.loop_adapter_folder(local, cached=True), local)
        self.assertIsNone(hub.loop_adapter_folder(None))

    def test_a_hub_loop_adapter_whose_download_fails_is_refused_by_its_kind(self):
        """`splash serve --loop-adapter` fetches the adapter itself, as
        `install/models.py prepare` does: a connection that drops mid-download
        is the same refusal on both, worded and classed by its kind, not an
        internal error with a traceback."""
        import httpx

        request = httpx.Request("GET", "https://huggingface.co/owner/looped")
        with mock.patch("install.hub.Repository.resolve") as resolve:
            resolve.return_value.unreachable_reason = None
            resolve.return_value.download.side_effect = httpx.RemoteProtocolError(
                "peer closed connection", request=request
            )
            with self.assertRaises(hub.models.ModelError) as caught:
                hub.loop_adapter_folder(
                    serve_options.HubLoopAdapter("owner/looped", "mlx/default_t2")
                )
        self.assertEqual(caught.exception.kind, "interrupted")
        self.assertTrue(
            str(caught.exception).startswith("cannot fetch owner/looped:mlx/default_t2")
        )


class SystemProxyTest(unittest.TestCase):
    def test_http_client_initializes_with_a_socks_fallback(self):
        import httpx

        proxies = {
            "http_proxy": "http://127.0.0.1:8080",
            "https_proxy": "http://127.0.0.1:8080",
            "all_proxy": "socks5://127.0.0.1:1080",
        }
        # HTTPX builds the fallback transport before making any request.
        with mock.patch.dict(os.environ, proxies, clear=True), httpx.Client():
            pass

    def test_a_socks_proxy_that_cannot_reach_the_hub_leaves_the_installed_commit(
        self,
    ):
        """ssh -D whose far end cannot reach the Hub closes the channel it was
        asked for without a SOCKS reply, which httpx raises as it is, as
        socksio's malformed reply: the Hub is unreachable, as through a proxy
        that refuses the connection, and the installed commit stands in."""
        from socksio.exceptions import ProtocolError

        error = ProtocolError("Malformed reply")
        with self.assertRaises(hub.models.ModelError) as refused:
            with hub.as_model_errors(f"cannot install {REPO}"):
                raise error
        self.assertEqual(refused.exception.kind, "offline")
        installed = "a" * 40
        with (
            mock.patch.object(hub, "take_system_proxy"),
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", False),
            mock.patch("huggingface_hub.HfApi.model_info", side_effect=error),
        ):
            repository = hub.Repository.resolve(REPO, installed=installed)
        self.assertEqual(
            (repository.revision, repository.unreachable_kind), (installed, "offline")
        )
        self.assertEqual(repository.unreachable_reason, "Malformed reply")

    def test_the_hub_s_clients_take_the_system_proxy_where_the_environment_names_none(
        self,
    ):
        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        settings = {"exclude_simple": False, "exceptions": ["*.local", "169.254/16"]}
        with (
            mock.patch("urllib.request.getproxies_macosx_sysconf", return_value=system),
            mock.patch("_scproxy._get_proxy_settings", return_value=settings),
        ):
            environment = {"PATH": "/bin"}
            hub.take_system_proxy(environment)
            self.assertEqual(
                environment,
                {
                    "PATH": "/bin",
                    "http_proxy": "http://127.0.0.1:7890",
                    "https_proxy": "http://127.0.0.1:7890",
                    "no_proxy": "127.0.0.1,localhost,::1,*.local,169.254/16",
                },
            )
            # A NO_PROXY of the user's keeps its hosts, loopback added.
            environment = {"NO_PROXY": ".corp,localhost"}
            hub.take_system_proxy(environment)
            self.assertEqual(
                environment["no_proxy"],
                ".corp,localhost,127.0.0.1,::1,*.local,169.254/16",
            )
            # An environment that names a proxy, in either case, stays as it is.
            for name in ("https_proxy", "ALL_PROXY"):
                environment = {name: "http://proxy.corp:3128"}
                hub.take_system_proxy(environment)
                self.assertEqual(environment, {name: "http://proxy.corp:3128"})
        # A Mac without a system proxy changes nothing.
        with mock.patch("urllib.request.getproxies_macosx_sysconf", return_value={}):
            environment = {"PATH": "/bin"}
            hub.take_system_proxy(environment)
            self.assertEqual(environment, {"PATH": "/bin"})

    def test_httpx_builds_under_the_no_proxy_taken_from_the_system_and_the_user(self):
        """httpx refuses an IPv6 network and a bracketed IPv6 address in
        no_proxy: the one is left out, the other written bare, whoever named
        it, and every other host stays in its order."""
        import httpx

        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        loopback = "127.0.0.1,localhost,::1"
        kept = "*.local,169.254/16,10.0.0.0/8,localhost:8080"
        refused = "::1/128,fc00::/7,fe80::/10,[::1]"
        for exceptions, user, expected in (
            (f"{refused},{kept}", None, f"{loopback},{kept}"),
            (
                "*.local",
                f"[::1],.corp,{refused},10.0.0.0/8,localhost:8080",
                "::1,.corp,10.0.0.0/8,localhost:8080,127.0.0.1,localhost,*.local",
            ),
            # Hosts httpx takes as they are stay as they are.
            (kept, ".corp,::1", f".corp,::1,127.0.0.1,localhost,{kept}"),
        ):
            settings = {"exclude_simple": False, "exceptions": exceptions.split(",")}
            environment = {} if user is None else {"NO_PROXY": user}
            with (
                self.subTest(exceptions=exceptions, user=user),
                mock.patch(
                    "urllib.request.getproxies_macosx_sysconf", return_value=system
                ),
                mock.patch("_scproxy._get_proxy_settings", return_value=settings),
            ):
                hub.take_system_proxy(environment)
                with mock.patch.dict(os.environ, environment, clear=True):
                    httpx.Client().close()
                self.assertEqual(environment["no_proxy"], expected)

    def test_an_exception_that_holds_several_hosts_is_read_host_by_host(self):
        """One system exception may hold a comma, which separates hosts in
        no_proxy: httpx reads each, so each is kept or left out by itself."""
        import httpx

        system = {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}
        for exception, kept in (
            ("10.0.0.0/8,fe80::/10", "10.0.0.0/8"),
            ("*.local, fe80::/10", "*.local"),
        ):
            settings = {"exclude_simple": False, "exceptions": (exception,)}
            environment = {}
            with (
                self.subTest(exception=exception),
                mock.patch(
                    "urllib.request.getproxies_macosx_sysconf", return_value=system
                ),
                mock.patch("_scproxy._get_proxy_settings", return_value=settings),
            ):
                hub.take_system_proxy(environment)
                with mock.patch.dict(os.environ, environment, clear=True):
                    httpx.Client().close()
                self.assertEqual(
                    environment["no_proxy"], f"127.0.0.1,localhost,::1,{kept}"
                )


if __name__ == "__main__":
    unittest.main()
