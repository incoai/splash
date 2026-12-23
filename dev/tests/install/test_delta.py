"""A repository's new commit that changed a few tensors of a cached weight
file: Repository.download takes the file from the earlier commit's copy and
fetches only what changed (delta.update), and fetches it whole wherever that
cannot be done, as before (#1052)."""

import contextlib
import fcntl
import hashlib
import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests import fixture_files
from install import delta, hub

REPO = "owner/model"
EARLIER, COMMIT = "a" * 40, "c" * 40
GGUF = "Q4/model-00001-of-00002.gguf"
SAFETENSORS = "model-00001-of-00002.safetensors"
F32 = 0


def tensor(seed, size=1000):
    return random.Random(seed).randbytes(size)


def gguf(path, tensors, metadata=None):
    """A GGUF of the tensors, name -> bytes, each of 250 float32 values."""
    table = [(name, [len(data) // 4], F32, data) for name, data in tensors.items()]
    fixture_files.write_gguf(path, metadata or {"general.architecture": "qwen4"}, table)
    return path.read_bytes()


def safetensors(path, tensors):
    """A safetensors file of the tensors, name -> bytes, each F32."""
    fixture_files.write_safetensors(
        path, {name: ([len(data) // 4], "F32", data) for name, data in tensors.items()}
    )
    return path.read_bytes()


TENSORS = {f"blk.{layer}.ffn.weight": tensor(layer) for layer in range(6)}
# What the new commit changed: the last layer, rewritten whole, as Unsloth's
# MTP update rewrote its MTP layer.
CHANGED = TENSORS | {"blk.5.ffn.weight": tensor(50)}


class UpdateTest(unittest.TestCase):
    """REPO's commit EARLIER cached, and its commit COMMIT listed by the Hub,
    whose ranges read_range serves, recorded, and whose files a whole
    download (snapshot_download) writes."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        self.blobs = self.cache / hub.folder_name(REPO) / "blobs"
        self.blobs.mkdir(parents=True)
        self.remote = {}
        # Each blob of an earlier commit -> its content, which no update
        # changes: its installation serves it until the new one is published.
        self.earlier = {}
        self.ranges, self.downloads = [], []
        # Whether the Mac was kept awake for each range.
        self.is_awake, self.held = False, []
        self.stdout = io.StringIO()
        # What a range read raises, given its start, or None.
        self.failure = lambda start: None
        for name, replacement in (
            ("huggingface_hub.constants.HF_HUB_CACHE", str(self.cache)),
            ("huggingface_hub.snapshot_download", self.snapshot_download),
            ("install.hub._awake", self.awake),
            ("huggingface_hub.HfFileSystem", lambda: self),
            ("huggingface_hub.try_to_load_from_cache", lambda *a, **k: None),
            ("install.hub.read_range", self.read_range),
            ("install.hub.PROGRESS_INTERVAL", 0.001),
            # The sizes of a large file, in the fixtures' few KB.
            ("install.delta.WINDOW", 64),
            ("install.delta.PIECE", 256),
        ):
            patch = mock.patch(name, replacement, create=True)
            patch.start()
            self.addCleanup(patch.stop)

    @contextlib.contextmanager
    def awake(self):
        self.is_awake = True
        yield
        self.is_awake = False

    def cached(self, name, content, commit=EARLIER):
        """name at commit in the Hub cache, a link to its blob."""
        blob = self.blobs / hashlib.sha256(content).hexdigest()
        blob.write_bytes(content)
        self.earlier[blob] = content
        entry = self.cache / hub.folder_name(REPO) / "snapshots" / commit / name
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.symlink_to(os.path.relpath(blob, entry.parent))

    def publish(self, name, write, tensors, *, cached=TENSORS, **options):
        """name of the tensors at COMMIT on the Hub, and of cached at EARLIER
        in the Hub cache; the new content."""
        self.cached(name, write(self.root / "earlier", cached, **options))
        self.remote[name] = write(self.root / "remote", tensors, **options)
        return self.remote[name]

    def open(self, path, mode, *, revision, block_size):
        self.assertEqual(revision, COMMIT)
        return io.BytesIO(self.remote[path.removeprefix(REPO + "/")])

    def read_range(self, repo_id, revision, name, start, length):
        self.assertEqual((repo_id, revision), (REPO, COMMIT))
        if failure := self.failure(start):
            raise failure
        self.ranges.append((name, start, length))
        self.held.append(self.is_awake)
        return self.remote[name][start : start + length]

    def snapshot_download(
        self, repo_id, *, revision, allow_patterns, max_workers, tqdm_class=None
    ):
        """Each file linked from its blob, which is written first, whole,
        unless the Hub cache has it."""
        snapshot = self.cache / hub.folder_name(repo_id) / "snapshots" / revision
        for name in allow_patterns:
            blob = self.blobs / hashlib.sha256(self.remote[name]).hexdigest()
            if not blob.exists():
                self.downloads.append(name)
                blob.write_bytes(self.remote[name])
            entry = snapshot / name
            entry.parent.mkdir(parents=True, exist_ok=True)
            if not entry.is_symlink():
                entry.symlink_to(os.path.relpath(blob, entry.parent))
        return str(snapshot)

    def download(self, *names, lfs=True):
        """names downloaded at COMMIT; the bytes read by range."""
        repository = hub.Repository(
            REPO,
            COMMIT,
            set(self.remote),
            sizes={
                name: (
                    len(content),
                    hashlib.sha256(content).hexdigest()
                    if lfs
                    else hashlib.sha1(content).hexdigest(),
                )
                for name, content in self.remote.items()
            },
        )
        with (
            mock.patch.object(hub, "json_progress", True),
            contextlib.redirect_stdout(self.stdout),
        ):
            paths = repository.download(set(names or self.remote))
        for name, path in paths.items():
            self.assertEqual(path.read_bytes(), self.remote[name])
        self.assertEqual(list(self.blobs.glob("*.incomplete")), [])
        for blob, content in self.earlier.items():
            self.assertEqual(blob.read_bytes(), content)
        return sum(length for _, _, length in self.ranges)

    def windows(self):
        """The ranges read that compared a tensor's middle with the copy's."""
        return [read for read in self.ranges if read[2] == delta.WINDOW]

    def test_a_changed_tensor_is_all_a_new_commit_fetches(self):
        content = self.publish(GGUF, gguf, CHANGED)
        read = self.download()
        self.assertEqual(self.downloads, [])
        # The header and the changed tensor, its padding with it, and the
        # windows compared of the others.
        changed = content.index(CHANGED["blk.5.ffn.weight"])
        header = content.index(CHANGED["blk.0.ffn.weight"])
        self.assertEqual(read, header + len(content) - changed + 6 * delta.WINDOW)
        # The header and the windows are looked at before the download begins.
        self.assertIn(True, self.held)
        self.assertFalse(self.is_awake)
        self.assertIn(
            f"Updating {GGUF} from {EARLIER[:12]}'s copy: 0.00 GB of its "
            "0.00 GB changed.",
            self.stdout.getvalue(),
        )

    def test_tensors_a_new_header_moved_are_taken_from_the_copy(self):
        # A chat template fix: a longer header, every tensor at a new offset.
        self.cached(GGUF, gguf(self.root / "earlier", TENSORS))
        content = self.remote[GGUF] = gguf(
            self.root / "remote",
            TENSORS,
            metadata={"general.architecture": "qwen4", "template": "x" * 300},
        )
        read = self.download()
        self.assertEqual(self.downloads, [])
        header = content.index(TENSORS["blk.0.ffn.weight"])
        self.assertEqual(read, header + 6 * delta.WINDOW)

    def test_a_safetensors_file_fetches_only_its_changed_tensors(self):
        self.publish(SAFETENSORS, safetensors, CHANGED)
        self.download()
        self.assertEqual(self.downloads, [])
        fetched = {(start, length) for _, start, length in self.ranges}
        content = self.remote[SAFETENSORS]
        changed = content.index(CHANGED["blk.5.ffn.weight"])
        self.assertIn((changed, 256), fetched)
        self.assertNotIn(
            content.index(TENSORS["blk.1.ffn.weight"]), {s for s, _ in fetched}
        )

    def test_a_change_the_windows_miss_downloads_the_file_whole(self):
        # One value at the start of a tensor, outside the window compared.
        edited = TENSORS | {"blk.2.ffn.weight": b"x" + TENSORS["blk.2.ffn.weight"][1:]}
        self.publish(GGUF, gguf, edited)
        self.download()
        self.assertEqual(self.downloads, [GGUF])
        self.assertIn(
            f"Could not update {GGUF} from {EARLIER[:12]}'s copy (the file built "
            "is not the one the Hub lists (SHA-256)); downloading it whole.",
            self.stdout.getvalue(),
        )

    def test_a_file_most_of_which_changed_downloads_whole_unbuilt(self):
        requantized = {name: tensor(name + "new") for name in TENSORS}
        self.publish(GGUF, gguf, requantized)
        self.download()
        self.assertEqual(self.downloads, [GGUF])
        self.assertEqual(self.ranges, self.windows())
        self.assertIn(f"Most of {GGUF} changed", self.stdout.getvalue())

    def test_a_failed_range_read_downloads_the_file_whole(self):
        import httpx

        content = self.publish(GGUF, gguf, CHANGED)
        changed = content.index(CHANGED["blk.5.ffn.weight"])
        self.failure = lambda start: (
            httpx.ReadError("connection reset") if start > changed else None
        )
        self.download()
        self.assertEqual(self.downloads, [GGUF])
        self.assertIn(
            "(connection reset); downloading it whole.", self.stdout.getvalue()
        )

    def test_an_update_killed_midway_leaves_nothing_the_next_one_keeps(self):
        content = self.publish(GGUF, gguf, CHANGED)
        digest = hashlib.sha256(content).hexdigest()
        killed = self.blobs / f"{digest}.deadbeef.incomplete"
        killed.write_bytes(content[:100])
        self.download()
        self.assertFalse(killed.exists())
        self.assertEqual(self.downloads, [])

    def test_a_blob_another_download_writes_is_left_to_it(self):
        self.publish(GGUF, gguf, CHANGED)
        locks = self.cache / ".locks" / hub.folder_name(REPO)
        locks.mkdir(parents=True)
        digest = hashlib.sha256(self.remote[GGUF]).hexdigest()
        lock = os.open(locks / f"{digest}.lock", os.O_CREAT)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.download()
        # The whole download, which huggingface_hub makes wait for the lock.
        self.assertEqual(self.downloads, [GGUF])
        self.assertEqual(self.ranges, self.windows())

    def test_a_file_outside_lfs_or_without_tensors_downloads_whole(self):
        self.publish(GGUF, gguf, CHANGED)
        self.download(lfs=False)
        self.cached("tokenizer.json", b'{"a": 1}')
        self.remote["tokenizer.json"] = b'{"a": 2}'
        self.download("tokenizer.json")
        self.assertEqual(self.downloads, [GGUF, "tokenizer.json"])
        self.assertEqual(self.ranges, [])

    def test_a_file_no_earlier_commit_holds_downloads_whole(self):
        self.remote[GGUF] = gguf(self.root / "remote", CHANGED)
        self.download()
        self.assertEqual(self.downloads, [GGUF])
        self.assertEqual(self.ranges, [])

    def test_the_copy_is_cloned_where_the_volume_can(self):
        self.publish(GGUF, gguf, CHANGED)
        clones = []
        clone = delta._clone

        def recorded(copy, path):
            clones.append(clone(copy, path))
            return clones[-1]

        with mock.patch.object(delta, "_clone", recorded):
            self.download()
        # The test's temporary folder is on the Mac's APFS volume.
        self.assertEqual(clones, [True])

    def test_a_volume_that_cannot_clone_has_the_copy_written(self):
        self.publish(GGUF, gguf, CHANGED)
        with mock.patch.object(delta, "_clone", return_value=False):
            self.download()
        self.assertEqual(self.downloads, [])

    def test_the_room_check_counts_what_the_update_writes(self):
        content = self.publish(GGUF, gguf, CHANGED)
        rooms = []
        with mock.patch.object(hub, "_require_room", lambda _, n: rooms.append(n)):
            self.download()
        changed = len(content) - content.index(CHANGED["blk.5.ffn.weight"])
        header = content.index(CHANGED["blk.0.ffn.weight"])
        self.assertEqual(rooms, [changed + header])


if __name__ == "__main__":
    unittest.main()
