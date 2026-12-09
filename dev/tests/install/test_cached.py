import contextlib
import fcntl
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tests.installer_fixtures import (
    DENSE,
    DRAFT_COMMIT,
    GGML,
    ISTA,
    ISTA_TABLES,
    MODEL,
    PROCESSOR,
    QWEN4,
    RADIXARK_DRAFT,
    FakeHub,
    cached_snapshot,
    draft_dir,
    fake_hub,
    fixture,
    ista_qwen4,
    linked_table,
    mlx_target,
    prepared_towers,
    selection,
    tensor_table,
    vision_fixture,
    write_gguf,
    write_target,
)
from install import assembly, cached, hub, models, upstream


def vision_target(root):
    """An MLX target whose checkpoint holds its vision tower, as the app
    serves it."""
    shards = {
        "vision_tower.blocks.0.attn.qkv.weight": "model-00001-of-00002.safetensors",
        "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
    }
    mlx_target(root, DENSE)
    (root / "model.safetensors").unlink()
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": shards})
    )
    for name in set(shards.values()):
        (root / name).write_text(name)
    (root / "preprocessor_config.json").write_text(json.dumps(PROCESSOR))


def qwen4_gguf(root):
    """A Qwen4-35B-A3B GGUF repository of one variant, :Q2_0, and its vision
    projector, at root."""
    root.mkdir(parents=True)
    write_target(
        root / "model-Q2_0.gguf",
        fixture(native=True, family=QWEN4),
        tensor_table(QWEN4),
    )
    write_gguf(
        root / "mmproj-F32.gguf",
        vision_fixture(),
        [("v.patch_embd.weight", GGML["F32"])],
    )


def cached_main(cache, repo_id, commit, build):
    """repo_id at commit in the Hub cache as `hf download` of its default
    branch leaves it: its snapshot, and its commit recorded as refs/main."""
    cached_snapshot(cache, repo_id, commit, build)
    (cache / hub.folder_name(repo_id) / "refs").mkdir(exist_ok=True)
    (cache / hub.folder_name(repo_id) / "refs/main").write_text(commit)


def ista_with_projector(root):
    """ISTA-DASLab's Qwen4-35B-A3B GSQ-RCO repository (ista_qwen4) with its
    vision projector, as the app installs it."""
    ista_qwen4(root)
    write_gguf(
        root / "mmproj-Qwen4-35B-A3B-BF16.gguf",
        vision_fixture(),
        [("v.patch_embd.weight", GGML["F32"])],
    )


def readme(root):
    root.mkdir(parents=True)
    (root / "README.md").write_text("Notes")


class CachedTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"
        prepared_towers(self)

    def install_cached(self):
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            cached.install_cached(self.root / "app")

    def test_installs_what_the_cache_holds_whole_without_the_hub(self):
        """A model another Splash downloaded installs here from the cache, at
        the commit it recorded for the default branch; a repository of no
        model, one whose default branch no download recorded, or one only a
        --revision installed, installs nothing; an installed model is left as
        it is."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        fake.publish("owner/branch-only", "e" * 40, vision_target, branch="dev")
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(selection(self.root / "checkout", language_only=False))
            upstream.prepare(
                selection(
                    self.root / "checkout",
                    "owner/branch-only",
                    revision="dev",
                    language_only=False,
                )
            )
        cached_snapshot(self.cache, "someone/notes", "b" * 40, readme)
        (self.cache / "models--someone--notes/refs").mkdir()
        (self.cache / "models--someone--notes/refs/main").write_text("b" * 40)
        cached_snapshot(self.cache, "someone/unrecorded", "c" * 40, readme)
        fake.requests.clear(), fake.downloads.clear()
        # What the app lists once the script exits: the selection links.
        app = (self.root / "app").resolve()
        link = models.Selection.of(app, MODEL).link
        self.install_cached()
        self.assertEqual(models.selection_links(app), [link])
        with mock.patch.object(upstream, "prepare", wraps=upstream.prepare) as prepare:
            self.install_cached()
        self.assertEqual(models.selection_links(app), [link])
        self.assertNotIn(MODEL, [call.args[0].model for call in prepare.call_args_list])
        self.assertEqual((fake.requests, fake.downloads), ([], []))

    def test_installations_of_an_earlier_release_gain_their_option_records(self):
        """What the app runs as it launches gives an installation made
        before 1.7.4 the record its options are offered by, from the files
        it links and without the Hub; one whose record has it is not
        touched, nor one whose files are gone."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        fake.publish("owner/other", "e" * 40, vision_target)
        app = (self.root / "app").resolve()
        build = assembly.build

        def older(models_root, record, files):
            for key in upstream.OPTION_KEYS:
                del record[key]
            return build(models_root, record, files)

        chosen = [selection(app, language_only=False)]
        chosen.append(selection(app, "owner/other", language_only=False))
        with (
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(assembly, "build", older),
        ):
            for one in chosen:
                upstream.prepare(one)
        shutil.rmtree(fake.snapshot("owner/other", "e" * 40))
        before = [one.link.resolve() for one in chosen]
        fake.requests.clear(), fake.downloads.clear()
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            upstream.bring_records_current(chosen[0].models_root)
            record = assembly.verify(chosen[0].link)
            self.assertLessEqual(upstream.OPTION_KEYS, record.keys())
            self.assertNotEqual(chosen[0].link.resolve(), before[0])
            # The other's files are gone: it stays as it was.
            self.assertEqual(chosen[1].link.resolve(), before[1])
            current = chosen[0].link.resolve()
            # As the app runs it, for the records alone: nothing is installed.
            with mock.patch.object(cached, "install_cached") as installs:
                cached.main(
                    ["--models", str(chosen[0].models_root), "--records"]
                    + ["--first", MODEL]
                )
            installs.assert_not_called()
            self.assertEqual(chosen[0].link.resolve(), current)
        self.assertEqual((fake.requests, fake.downloads), ([], []))
        with contextlib.redirect_stdout(io.StringIO()) as output:
            upstream.prepare(chosen[0])
        self.assertIn("is already installed", output.getvalue())

    def test_the_launch_removes_the_partial_files_killed_downloads_left(self):
        """The app's Cancel and Quit kill a download, of a model that may
        never download again, and no download reuses its partial files: what
        the app runs as it launches removes them in every repository, but
        those a live download writes, which holds its lock. The files a
        killed download finished stay."""
        fake_hub(self, self.cache)
        cached_snapshot(self.cache, "someone/notes", "b" * 40, readme)
        blobs = self.cache / hub.folder_name("someone/notes") / "blobs"
        finished = sorted(blobs.iterdir())
        # The blob each repository's killed download was writing.
        writing = {MODEL: "e", "someone/notes": "f", DENSE.draft_repo: "c"}
        partial = {}
        for repo, blob in writing.items():
            folder = self.cache / hub.folder_name(repo) / "blobs"
            folder.mkdir(parents=True, exist_ok=True)
            partial[repo] = folder / f"{blob * 64}.0a1b.incomplete"
            partial[repo].write_bytes(b"partial")
        # The draft's download goes on, holding its lock as huggingface_hub
        # does.
        locks = self.cache / ".locks" / hub.folder_name(DENSE.draft_repo)
        locks.mkdir(parents=True)
        lock = os.open(locks / f"{'c' * 64}.lock", os.O_CREAT)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (
            mock.patch.dict(os.environ),
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
        ):
            cached.main(["--models", str(self.root / "app")])
        self.assertEqual(
            {repo: path.exists() for repo, path in partial.items()},
            {MODEL: False, "someone/notes": False, DENSE.draft_repo: True},
        )
        self.assertEqual(sorted(blobs.iterdir()), finished)

    def test_an_installation_whose_files_are_gone_installs_again(self):
        """An installation whose snapshot was deleted from the cache, which
        the app then no longer lists, is not present, and installs again
        from the commit the cache holds now."""
        fake = fake_hub(self, self.cache)
        fake.publish(MODEL, "d" * 40, vision_target)
        checkout = selection(self.root / "checkout", language_only=False)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(checkout)
        self.install_cached()
        link = models.Selection.of((self.root / "app").resolve(), MODEL).link
        self.assertTrue(cached.present(link))
        fake.publish(MODEL, "f" * 40, vision_target)
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.prepare(checkout)
        shutil.rmtree(fake.snapshot(MODEL, "d" * 40))
        self.assertFalse(cached.present(link))
        self.install_cached()
        self.assertEqual(
            assembly.verify(link)["sources"]["target"]["revision"], "f" * 40
        )

    def test_a_model_with_its_familys_former_draft_alone_installs_with_it(self):
        """A Qwen4-35B-A3B GGUF the cache holds beside RadixArk's draft, the
        family's before 1.8.0, and not incoai's, its draft now, or only the
        part of it a download stopped before its weights left, installs with
        RadixArk's, as 1.7.8 installed it, for the app to offer its update
        (AppState.awaitingDraft); with both whole in the cache, the family's
        own."""
        FakeHub(self, self.cache)  # Its Hub cache and records of pins; no Hub.
        repo, former, own = (
            "someone/Qwen4-35B-A3B-GGUF",
            RADIXARK_DRAFT,
            QWEN4.draft_repo,
        )
        cached_main(self.cache, repo, "a" * 40, qwen4_gguf)
        cached_main(self.cache, former, "b" * 40, lambda p: draft_dir(p, QWEN4))
        cached_main(
            self.cache,
            own,
            DRAFT_COMMIT,
            lambda p: (draft_dir(p, QWEN4) / "model.safetensors").unlink(),
        )
        app = (self.root / "app").resolve()
        link = models.Selection.of(app, repo + ":Q2_0").link
        self.install_cached()
        self.assertEqual(models.selection_links(app), [link])
        self.assertEqual(
            assembly.verify(link)["sources"]["draft"],
            {"repo": former, "revision": "b" * 40},
        )
        cached_main(
            self.cache,
            own,
            DRAFT_COMMIT,
            lambda p: (p / "model.safetensors").write_bytes(b"draft"),
        )
        other = (self.root / "other").resolve()
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            cached.install_cached(other)
        self.assertEqual(
            assembly.verify(models.Selection.of(other, repo + ":Q2_0").link)["sources"][
                "draft"
            ],
            {"repo": own, "revision": DRAFT_COMMIT},
        )

    def test_a_model_installed_with_the_n_gram_table_its_id_names_is_present(self):
        """A split GGUF installed by :VARIANT-ngram-TYPE, with the shared
        table its ID names, is on this Mac for the scan, which installs it by
        no other ID, :VARIANT, whichever table the cache holds; once removed,
        nothing of it is left to install."""
        fake = fake_hub(self, self.cache)
        fake.publish(ISTA, "a" * 40, ista_with_projector)
        app = (self.root / "app").resolve()
        for kind in ("Q8_0", "BF16"):
            with self.subTest(table=kind):
                chosen = models.Selection.of(app, f"{ISTA}:IQ3_XXS-ngram-{kind}")
                with contextlib.redirect_stdout(io.StringIO()):
                    upstream.prepare(chosen)
                self.assertEqual(linked_table(chosen.link), ISTA_TABLES[kind])
                fake.requests.clear(), fake.downloads.clear()
                self.install_cached()
                self.assertEqual(models.selection_links(app), [chosen.link])
                self.assertEqual((fake.requests, fake.downloads), ([], []))
                upstream.remove(chosen)
                self.install_cached()
                self.assertEqual(models.selection_links(app), [])

    def test_candidates_follow_the_installer_s_names(self):
        """One ID for each GGUF target the cached files hold whole, which
        selects it from them and from the Hub's listing of all the
        repository's files alike: a suggested one, or else its own."""
        suggested = {"owner/m-GGUF": ["owner/m-GGUF:UD-Q4_K_M", "owner/m-GGUF:IQ1_S"]}
        root_split = {"m-Q2_0-00001-of-00002.gguf", "m-Q2_0-00002-of-00002.gguf"}
        hub_files = {
            f"m-{variant}.gguf"
            for variant in ("Q4_K_M", "Q8_0", "UD-Q4_K_M", "UD-Q8_0", "UD-IQ1_S")
        } | {"mmproj-BF16.gguf", "m.gguf", *root_split}
        for cached_files, expected in (
            # Variants named as on the Hub, not past the words only the
            # cached files share.
            (
                {"m-UD-Q4_K_M.gguf", "m-UD-Q8_0.gguf", "mmproj-BF16.gguf"},
                ["owner/m-GGUF:UD-Q4_K_M", "owner/m-GGUF:UD-Q8_0"],
            ),
            ({"m-Q4_K_M.gguf"}, ["owner/m-GGUF:Q4_K_M"]),
            # A root GGUF beside a split GGUF's folder; an incomplete split
            # holds no model whole.
            (
                {
                    "m-Q4_K_M.gguf",
                    "BF16/m-BF16-00001-of-00002.gguf",
                    "BF16/m-BF16-00002-of-00002.gguf",
                    "Q2_0/m-Q2_0-00001-of-00002.gguf",
                    "README.md",
                },
                ["owner/m-GGUF:BF16", "owner/m-GGUF:Q4_K_M"],
            ),
            # A split GGUF's folder takes the ID that names it exactly, before
            # a root file whose name only ends in -VARIANT.
            (
                {
                    "m-UD-IQ1_S.gguf",
                    "m-Q8_0.gguf",
                    "IQ1_S/m-IQ1_S-00001-of-00002.gguf",
                    "IQ1_S/m-IQ1_S-00002-of-00002.gguf",
                },
                ["owner/m-GGUF:IQ1_S", "owner/m-GGUF:Q8_0", "owner/m-GGUF:UD-IQ1_S"],
            ),
            # Folders whose names differ in case alone are one target, as
            # :VARIANT names a folder whatever its case.
            (
                {"BF16/m-BF16-00001-of-00002.gguf", "bf16/m-BF16-00002-of-00002.gguf"},
                ["owner/m-GGUF:BF16"],
            ),
            # A split GGUF's parts in the root are one target, which an
            # incomplete one is not.
            (
                root_split | {"m-Q4_K_M.gguf"},
                ["owner/m-GGUF:Q2_0", "owner/m-GGUF:Q4_K_M"],
            ),
            (
                {"m-Q2_0-00001-of-00002.gguf", "m-Q4_K_M.gguf"},
                ["owner/m-GGUF:Q4_K_M"],
            ),
            # No ID selects the GGUF named as the model beside another.
            ({"m.gguf", "m-Q8_0.gguf"}, ["owner/m-GGUF:Q8_0"]),
        ):
            with self.subTest(cached=sorted(cached_files)):
                ids = cached.candidates("owner/m-GGUF", cached_files, {})
                self.assertEqual(ids, expected)
                for model in ids:
                    variant = model.partition(":")[2] or None
                    self.assertEqual(
                        upstream.select_gguf(cached_files, variant)[0],
                        upstream.select_gguf(
                            hub_files | {n for n in cached_files if "/" in n},
                            variant,
                        )[0],
                    )
        # The parts' merge beside them takes the ID both are named by.
        merged = root_split | {"m-Q2_0.gguf"}
        self.assertEqual(
            cached.candidates("owner/m-GGUF", merged, {}), ["owner/m-GGUF:Q2_0"]
        )
        self.assertEqual(upstream.select_gguf(merged, "Q2_0")[0], ["m-Q2_0.gguf"])
        # A suggested repository's cached files take its suggested IDs, and
        # the others their own.
        self.assertEqual(
            cached.candidates(
                "owner/m-GGUF", {"m-UD-IQ1_S.gguf", "m-Q8_0.gguf"}, suggested
            ),
            ["owner/m-GGUF:Q8_0", "owner/m-GGUF:IQ1_S"],
        )
        # A file named for another model than the repository's is named past
        # its first word.
        self.assertEqual(
            cached.candidates("owner/x-GGUF", {"m-Q4_K_M.gguf", "m-Q8_0.gguf"}, {}),
            ["owner/x-GGUF:Q4_K_M", "owner/x-GGUF:Q8_0"],
        )
        self.assertEqual(cached.candidates("owner/m", {"m.gguf"}, {}), ["owner/m"])
        self.assertEqual(
            cached.candidates("owner/m-4bit", {"config.json", "model.safetensors"}, {}),
            ["owner/m-4bit"],
        )


if __name__ == "__main__":
    unittest.main()
