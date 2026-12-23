import contextlib
import dataclasses
import io
import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from huggingface_hub.errors import GatedRepoError

from dev.tests.generation_fixtures import (
    IDEOGRAM,
    PICTURE,
    QWEN,
    REFERENCES,
    VIDEO,
    Z_IMAGE,
    publish,
)
from dev.tests.installer_fixtures import FakeHub, blob_bytes, pins
from dev.tests.server_fixtures import keep_stop_signals
from dev.tools import write_generation_models
from install import (
    assembly,
    cached,
    diffusion,
    generation_models,
    hub,
    models,
    paths,
    upstream,
)
from server import serve_options
from server.dialects import generation

TEXT_ENCODER = "text_encoder/model.safetensors"


# As it is shipped: the tests' own files are shorter.
TABLE = diffusion._sizes()


class DiffusionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        keep_stop_signals(self)
        self.root = Path(temporary.name).resolve()
        self.models = self.root / "models"
        self.hub = FakeHub(self, self.root / "hub")
        patch = mock.patch.object(models, "run_engine")
        self.engine = patch.start()
        self.addCleanup(patch.stop)
        self.sizes = publish(
            self.hub, *(model.name for model in generation_models.MODELS)
        )
        table = mock.patch.object(diffusion, "_sizes", lambda: self.sizes)
        table.start()
        self.addCleanup(table.stop)

    def link(self, name):
        return models.Selection.of(self.models, name).link

    def run_installer(self, name, *arguments):
        """models.main's status, JSON events and other lines."""
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as output,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            status = models.main(
                ["--models", str(self.models), "--model", name, *arguments]
            )
        lines = output.getvalue().splitlines()
        events = [json.loads(line) for line in lines if line.startswith("{")]
        return status, events, [line for line in lines if not line.startswith("{")]

    def install(self, name):
        """What `prepare` did with the model, and the lines it printed."""
        status, events, lines = self.run_installer(name, "prepare", "--json-progress")
        self.assertEqual((status, events[-1]["event"]), (0, "prepared"), events)
        return events[-1]["outcome"], lines

    def test_every_model_is_named_as_serve_names_one(self):
        for model in generation_models.MODELS:
            self.assertEqual(serve_options.parse_model_id(model.name), model.name)
            self.assertIs(generation_models.named(model.name.upper()), model)
            self.assertIn("target", model.sources)
            # With all its adapters. A record names each source by a role of its
            # own: the snapshot of one left out would not be pinned.
            whole = model.with_steps(*model.steps)
            self.assertEqual(
                set(whole.sources.values()),
                {source for source, _ in whole.files.values()},
            )
            for source in whole.sources.values():
                self.assertTrue(models.is_hex_digest(source.revision, 40))
        self.assertIsNone(generation_models.named("mlx-community/Qwen3.8-27B-4bit"))

    def test_the_table_that_the_app_reads_is_current(self):
        self.assertEqual(
            diffusion.TABLE.read_text(),
            write_generation_models.written(TABLE),
            "write it again: dev/tools/write_generation_models.py",
        )

    def test_the_table_has_the_bytes_of_the_files_that_the_docs_add_up(self):
        def size(files):
            return f"{sum(TABLE[file] for file in files) / 1e9:.1f} GB"

        def files(model):
            return set(model.files.values())

        def in_all_steps(model):
            return files(model.with_steps(*model.steps))

        self.assertEqual(
            TABLE.keys(), set().union(*map(in_all_steps, generation_models.MODELS))
        )
        guide = (paths.ROOT / "docs/generate.md").read_text()
        readme = (paths.ROOT / "README.md").read_text()
        for model in generation_models.MODELS:
            with self.subTest(model=model.name):
                rows = "\n".join(re.findall(rf"^\| `{model.name}` .*", guide, re.M))
                self.assertIn(f"| {size(files(model))} |", rows)
                if f"`--model {model.name}`" in readme:
                    self.assertIn(size(files(model)), readme)
                if not model.quantized:
                    [int8] = (
                        other
                        for other in generation_models.MODELS
                        if other.quantized and other.title == model.title
                    )
                    more = size(files(model) - files(int8))
                    self.assertIn(f"| {more} more |", rows)
        qwen = generation_models.named(QWEN)
        later = size(in_all_steps(qwen) - files(qwen))
        self.assertIn(f"is asked for: {later}", guide.replace("\n", " "))

    def test_what_a_download_takes_is_told_before_it_and_without_the_hub(self):
        sizes = self.sizes

        def wanting(name, steps=None):
            return diffusion.wanting(models.Selection.of(self.models, name), steps)

        def size(files):
            return sum(sizes[file] for file in set(files))

        qwen, ideogram = map(generation_models.named, (QWEN, IDEOGRAM))
        in_four = qwen.with_steps(4).files
        with mock.patch.object(hub, "_available_bytes", lambda _: 1000):
            asked = wanting(QWEN)
            self.assertEqual(asked["bytes"], size(qwen.files.values()))
            self.assertEqual((asked["title"], asked["url"]), (qwen.title, qwen.license))
            self.assertIn("for research and evaluation alone", asked["notice"])
            self.assertIsNone(asked["accept"])
            self.assertEqual(asked["room"], 1000)
            self.assertEqual(
                wanting(IDEOGRAM)["accept"], f"https://huggingface.co/{IDEOGRAM}"
            )
            self.assertEqual((self.hub.requests, self.hub.downloads), ([], []))
            self.assertFalse(self.hub.cache.exists() or self.models.exists())

            self.install(QWEN)
            self.assertEqual(wanting(QWEN)["bytes"], 0)
            self.assertEqual(
                wanting(QWEN, 4)["bytes"],
                size(in_four.values()) - size(qwen.files.values()),
            )
            # Of another model, what the two share is here.
            self.assertEqual(
                wanting(IDEOGRAM)["bytes"],
                size(set(ideogram.files.values()) - set(qwen.files.values())),
            )
            # The model's own page has to be asked for its own files alone.
            for source, file in set(ideogram.files.values()):
                if source == ideogram.sources["target"]:
                    entry = hub.snapshot(source.repo, "a" * 40) / file
                    entry.parent.mkdir(parents=True, exist_ok=True)
                    entry.write_bytes(bytes(sizes[source, file]))
            self.assertEqual(
                (wanting(IDEOGRAM)["bytes"], wanting(IDEOGRAM)["accept"]), (0, None)
            )
            # One cut short is not here, and what a stopped download left is room.
            entry.write_bytes(b"")
            partial = hub.folder(IDEOGRAM) / "blobs/f0.1a.incomplete"
            partial.parent.mkdir()
            partial.write_bytes(bytes(7))
            asked = wanting(IDEOGRAM)
            self.assertGreater(asked["bytes"], 0)
            taken = partial.stat().st_blocks * 512
            self.assertGreater(taken, 7)
            self.assertEqual(asked["room"], 1000 + taken)

    def test_an_installation_links_the_files_a_model_names(self):
        for model in generation_models.MODELS:
            with self.subTest(model=model.name):
                self.hub.requests.clear()
                self.assertEqual(self.install(model.name)[0], upstream.UPDATED)
                # Each repository is asked for once, whatever its roles.
                self.assertCountEqual(
                    self.hub.requests,
                    {(s.repo, s.revision) for s in model.sources.values()},
                )
                link = self.link(model.name)
                for path, (source, file) in model.files.items():
                    self.assertEqual((link / path).read_text(), f"{source.repo}/{file}")
                self.assertEqual(self.run_installer(model.name, "verify")[0], 0)
                record = assembly.verify(link)
                self.assertEqual(record["model"], model.name)
                self.assertEqual(record["family"], model.family.name)
                self.assertFalse(assembly.language_model(record))
                # No family `splash serve` serves is found in it.
                self.assertIsNone(assembly.family(link))

    def test_an_installed_model_starts_without_a_request_or_a_check(self):
        self.install(VIDEO)
        self.hub.requests.clear()
        self.engine.reset_mock()
        self.hub.failure = httpx.ConnectError("[Errno 8] nodename nor servname")
        self.assertEqual(self.install(VIDEO)[0], upstream.UP_TO_DATE)
        self.assertEqual(self.hub.requests, [])
        self.engine.assert_not_called()

    def test_a_damaged_file_is_downloaded_again(self):
        """Whether it was cut short, as by a crash, or holds other bytes, and
        never recorded as whole by its blob's name."""
        self.install(VIDEO)
        model, link = generation_models.named(VIDEO), self.link(VIDEO)

        def damaged(path, content):
            """The file at the assembly path given, its content replaced."""
            (link / path).write_bytes(content)
            self.hub.downloads.clear()
            self.assertEqual(self.run_installer(VIDEO, "verify")[0], 1)
            source, name = model.files[path]
            return f"{source.repo}/{name}"

        for path in (TEXT_ENCODER, "tokenizer/tokenizer.json"):
            whole = (link / path).read_bytes()
            for content in (whole[:10], bytes(len(whole))):
                with self.subTest(path=path, content=content):
                    name = damaged(path, content)
                    self.assertEqual(self.install(VIDEO)[0], upstream.UPDATED)
                    self.assertEqual(self.hub.downloads, [name])
                    self.assertEqual((link / path).read_bytes(), whole)
                    self.assertEqual(
                        self.run_installer(VIDEO, "verify", "--full")[0], 0
                    )
        # Of an installation that is gone, the size the Hub lists tells.
        name = damaged(TEXT_ENCODER, b"cut")
        shutil.rmtree(self.models)
        self.install(VIDEO)
        self.assertEqual(self.hub.downloads, [name])
        # Without the Hub it is refused, until there is one.
        for content in (b"cut", bytes((link / TEXT_ENCODER).stat().st_size)):
            name = damaged(TEXT_ENCODER, content)
            self.hub.failure = httpx.ConnectError("no route")
            status, [refused], _ = self.run_installer(VIDEO, "prepare")
            self.assertEqual((status, refused["kind"]), (1, "offline"))
            self.assertIn(name.removeprefix(f"{VIDEO}/"), refused["message"])
            self.hub.failure = None
            self.install(VIDEO)
            self.assertEqual(self.hub.downloads, [name])
        # The same bytes at another time are no damage.
        (link / TEXT_ENCODER).write_bytes((link / TEXT_ENCODER).read_bytes())
        self.hub.downloads.clear()
        self.install(VIDEO)
        self.assertEqual(self.hub.downloads, [])
        self.assertEqual(self.run_installer(VIDEO, "verify")[0], 0)

    def test_a_model_whose_files_are_gone_is_not_installed(self):
        """As where the volume of its Hub cache is not mounted: the API offers
        the models left, and an installation downloads it again."""
        for name in (PICTURE, QWEN):
            self.install(name)
        source, _ = generation_models.named(PICTURE).files["denoiser/model.safetensors"]
        shutil.rmtree(self.hub.cache / hub.folder_name(source.repo))
        self.assertTrue(assembly.recorded(self.link(PICTURE)))
        with mock.patch.object(paths, "MODELS", self.models):
            self.assertEqual([m.name for m in generation.models()], [QWEN])
        self.assertEqual(self.install(PICTURE)[0], upstream.UPDATED)
        self.assertEqual(self.run_installer(PICTURE, "verify")[0], 0)

    def test_what_some_steps_alone_need_comes_with_their_first_use(self):
        model = generation_models.named(QWEN)
        [adapter] = model.adapters
        added = {f"{source.repo}/{file}" for source, file in adapter.files.values()}
        size = sum(
            (self.hub.remote / source.repo / source.revision / file).stat().st_size
            for source, file in adapter.files.values()
        )
        link = self.link(QWEN)
        selection = models.Selection.of(self.models, QWEN)
        steps = ("prepare", "--steps", "4", "--json-progress")

        def ready():
            return [diffusion.installed(selection, number) for number in (None, 8, 4)]

        self.install(QWEN)
        self.assertEqual(ready(), [True, True, False])
        self.assertFalse(added & set(self.hub.downloads))
        self.assertNotIn(adapter.source.repo, [repo for repo, _ in self.hub.requests])

        # Neither the Hub nor room for them: the model goes on as it is.
        self.hub.failure = httpx.ConnectError("no route")
        status, [refused], _ = self.run_installer(QWEN, *steps)
        self.assertEqual((status, refused["kind"]), (1, "offline"))
        self.assertRegex(
            refused["message"],
            f"^{QWEN} lacks what 4 steps need, and cannot download it: no connection to "
            r"the Hub \(.*no route.*\)\. 8 steps need nothing more$",
        )
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            status, [refused], _ = self.run_installer(QWEN, *steps)
        self.assertRegex(
            refused["message"], "HF_HUB_OFFLINE is set.* 8 steps need noth"
        )
        self.assertEqual(self.install(QWEN)[0], upstream.UP_TO_DATE)
        self.hub.failure = None
        with mock.patch.object(hub, "_available_bytes", lambda path: 0):
            status, [refused], [told, *_] = self.run_installer(QWEN, *steps)
        self.assertEqual(
            (status, refused["kind"], refused["needed"]), (1, "disk", size)
        )
        self.assertEqual(
            told,
            f"Installing {QWEN} for 4 steps, with LightX2V's Lightning v2 RL, which has "
            f"the model's license: {size / 1e9:.2f} GB to download. "
            f"{model.family.notice}: {model.license}",
        )
        self.assertEqual(ready(), [True, True, False])

        # They alone are asked for, downloaded and counted.
        self.hub.requests.clear()
        self.hub.downloads.clear()
        status, events, _ = self.run_installer(QWEN, *steps)
        self.assertEqual((status, events[-1]["outcome"]), (0, upstream.UPDATED))
        self.assertEqual(set(self.hub.downloads), added)
        self.assertCountEqual(
            self.hub.requests,
            {(source.repo, source.revision) for source, _ in adapter.files.values()},
        )
        self.assertEqual({event["total"] for event in events[:-1]}, {size})
        self.assertEqual((events[0]["done"], events[-2]["done"]), (0, size))
        self.assertEqual(ready(), [True, True, True])
        self.assertEqual(self.run_installer(QWEN, "verify")[0], 0)
        self.assertEqual(
            set(assembly.recorded(link)["files"]), {*model.files, *adapter.files}
        )

        # They stay with the model, also where it is repaired.
        self.assertEqual(self.install(QWEN)[0], upstream.UP_TO_DATE)
        (link / TEXT_ENCODER).write_bytes(b"cut")
        self.hub.downloads.clear()
        self.install(QWEN)
        self.assertEqual(len(self.hub.downloads), 1)
        self.assertEqual(ready(), [True, True, True])

        # Where they are gone, as with their repository's cache, the model needs
        # no connection to go on without them.
        shutil.rmtree(self.hub.cache / hub.folder_name(adapter.source.repo))
        self.assertEqual(ready(), [True, True, False])
        self.hub.failure = httpx.ConnectError("no route")
        self.assertEqual(self.install(QWEN)[0], upstream.UPDATED)
        self.assertEqual(self.run_installer(QWEN, "verify")[0], 0)
        self.assertEqual(set(assembly.recorded(link)["files"]), {*model.files})

    def test_what_some_steps_need_goes_with_the_model(self):
        """But where another installation has it."""
        steps = ("prepare", "--steps", "4")
        self.assertEqual(self.run_installer(QWEN, *steps)[0], 0)
        whole = blob_bytes(self.hub.cache)
        with mock.patch.object(self, "models", self.root / "others"):
            self.assertEqual(self.run_installer(QWEN, *steps)[0], 0)
        self.assertEqual(blob_bytes(self.hub.cache), whole)
        self.assertEqual(self.run_installer(QWEN, "remove")[0], 0)
        self.assertEqual(blob_bytes(self.hub.cache), whole)
        with mock.patch.object(self, "models", self.root / "others"):
            self.assertEqual(self.run_installer(QWEN, "verify")[0], 0)
            self.assertEqual(self.run_installer(QWEN, "remove")[0], 0)
        self.assertEqual((blob_bytes(self.hub.cache), pins(self.hub.cache)), (0, []))

    def test_steps_that_a_model_does_not_make_install_nothing(self):
        for name, number in ((QWEN, "6"), (PICTURE, "4"), ("owner/model", "4")):
            with (
                self.subTest(model=name),
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                models.parse_args(["--model", name, "prepare", "--steps", number])
            self.assertIn(
                f"--steps: {name} makes nothing in {number}", error.getvalue()
            )

    def test_a_gpu_the_engine_refuses_is_refused_before_a_download(self):
        self.engine.side_effect = models.EngineRefusal("this Mac's GPU")
        status, [refused], _ = self.run_installer(VIDEO, "prepare")
        self.assertEqual((status, refused["message"]), (1, "this Mac's GPU"))
        self.assertEqual(self.engine.call_args.args[0], ["device-check", "generate"])
        self.assertEqual(self.hub.requests, [])

    def test_the_options_of_a_language_model_are_refused(self):
        for options, named in (
            (["--revision", "main"], "--revision"),
            (
                ["--draft-model", "owner/draft", "--language-only"],
                "--draft-model or --language-only",
            ),
        ):
            with (
                self.subTest(options=options),
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit),
            ):
                models.parse_args(["--model", VIDEO, *options, "prepare"])
            self.assertIn(f"{VIDEO} is a fixed set of files", error.getvalue())
            self.assertIn(f"takes no {named}\n", error.getvalue())

    def test_a_release_that_names_other_files_installs_them(self):
        self.install(VIDEO)
        model = generation_models.named(VIDEO)
        source, file = model.files["pixels/model.safetensors"]
        path = self.hub.remote / source.repo / source.revision / "vae/other"
        self.sizes[source, "vae/other"] = path.write_text("other")
        moved = dataclasses.replace(
            model,
            files=model.files | {"pixels/model.safetensors": (source, "vae/other")},
        )
        self.hub.downloads.clear()
        with mock.patch.object(generation_models, "MODELS", (moved,)):
            self.assertEqual(self.install(VIDEO)[0], upstream.UPDATED)
        self.assertEqual(self.hub.downloads, [f"{source.repo}/vae/other"])
        self.assertEqual(
            (self.link(VIDEO) / "pixels/model.safetensors").read_text(), "other"
        )

    def test_a_model_comes_with_an_adapter_for_all_steps_but_its_own(self):
        for name, own, others in (
            (VIDEO, (), (6, 8, 4, 2)),
            (REFERENCES, (), (6,)),
            (PICTURE, (), ()),
            (QWEN, (8,), (4,)),
            (Z_IMAGE, (8,), ()),
            (IDEOGRAM, (12,), ()),
        ):
            with self.subTest(model=name):
                model = generation_models.named(name)
                self.assertEqual(model.steps, own + others)
                self.assertEqual([a.steps for a in model.adapters], list(others))
                self.assertEqual(model.video, name in (VIDEO, REFERENCES))
                self.assertEqual(
                    generation_models.FAST_PIXELS in model.files, model.video
                )
                whole = model.with_steps(*model.steps)
                for adapter in model.adapters:
                    self.assertEqual(whole.files[adapter.path][1], adapter.file)
                    # Those that come later say whose they are.
                    self.assertEqual(adapter.path not in model.files, name == QWEN)
                    self.assertEqual(bool(adapter.title), name == QWEN)

    def test_the_models_share_what_reads_a_prompt(self):
        self.install(VIDEO)
        self.hub.downloads.clear()
        self.install(PICTURE)
        self.assertEqual(
            set(self.hub.downloads),
            {
                f"{source.repo}/{file}"
                for source, file in generation_models.named(PICTURE).files.values()
                if (source, file) not in generation_models.named(VIDEO).files.values()
            },
        )
        # And the video models all but the denoiser, its adapters and the guide for
        # references.
        self.hub.downloads.clear()
        self.install(REFERENCES)
        self.assertEqual(
            {name.rpartition("/")[2] for name in self.hub.downloads},
            {
                "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "pika_h3_flex_ref2va_v1_bf16.safetensors",
                "VIDEO_PROMPT_WRITING_GUIDE_ref_en.md",
            },
        )
        self.run_installer(REFERENCES, "remove")
        # Removing one leaves the other whole, and the last frees all.
        encoder = self.link(PICTURE) / TEXT_ENCODER
        status, [removed], _ = self.run_installer(VIDEO, "remove")
        self.assertEqual((status, removed["event"]), (0, "removed"))
        self.assertGreater(removed["bytes"], 0)
        self.assertTrue(encoder.is_file())
        self.assertFalse(self.link(VIDEO).is_symlink())
        self.run_installer(PICTURE, "remove")
        self.assertEqual((blob_bytes(self.hub.cache), pins(self.hub.cache)), (0, []))

    def test_every_model_comes_in_16_bits_too(self):
        """After those in int8, one of which runs unless one is named; beside
        which it downloads the weights that are int8 there, and no others."""
        in_int8 = [model for model in generation_models.MODELS if model.quantized]
        self.assertEqual(generation_models.MODELS[: len(in_int8)], tuple(in_int8))
        encoder = "qwen3vl_32b_minimax_h3_bf16"
        pixels = {"minimax_h3_video_vae_fp16", "minimax_h3_sol_vae_fp16"}
        exact = {
            f"{VIDEO}:BF16": {"minimax_h3_fl2va_pruned_bf16", encoder, *pixels},
            f"{REFERENCES}-BF16": {"minimax_h3_ref2va_pruned_bf16", encoder, *pixels},
            f"{PICTURE}:BF16": {"minimax_h3_image_pruned_bf16", encoder},
            f"{QWEN}-BF16": {"qwen_image_2.1_turbo_bf16", "qwen3vl_8b_bf16"},
            f"{Z_IMAGE}:BF16": {"z_image_turbo_bf16"},
            f"{IDEOGRAM}:BF16": {"ideogram_4.6_bf16", "qwen3vl_8b_bf16"},
        }
        self.assertEqual(
            [model.name for model in generation_models.MODELS[len(in_int8) :]],
            list(exact),
        )
        for model, (name, weights) in zip(in_int8, exact.items(), strict=True):
            with self.subTest(model=name):
                in_16_bits = generation_models.named(name)
                self.assertFalse(in_16_bits.quantized)
                self.assertEqual(
                    dataclasses.replace(
                        in_16_bits, name=model.name, files=model.files, quantized=True
                    ),
                    model,
                )
                self.install(model.name)
                self.hub.downloads.clear()
                self.install(name)
                self.assertEqual({Path(f).stem for f in self.hub.downloads}, weights)
                for path in in_16_bits.files:
                    self.assertNotIn("int8", (self.link(name) / path).read_text())
                self.run_installer(model.name, "remove")
                self.assertEqual(self.run_installer(name, "verify")[0], 0)
                self.run_installer(name, "remove")
                self.assertEqual(blob_bytes(self.hub.cache), 0)

    def test_a_size_in_a_shape_is_one_that_the_model_makes(self):
        ideogram, minimax = map(generation_models.named, (IDEOGRAM, PICTURE))
        for model, shape, area, size in (
            (minimax, (3, 2), 2048**2, (2496, 1664)),
            (ideogram, (3, 2), 2048**2, (2496, 1664)),
            # At most 6 times as long as wide.
            (ideogram, (9, 1), 2048**2, (4992, 832)),
            (ideogram, (1, 60_000), 1024**2, (416, 2496)),
            # In as many pixels a side would be too long, or too short.
            (ideogram, (6, 1), 4096**2, (8192, 1376)),
            (ideogram, (1, 6), 256**2, (256, 1536)),
            # To the nearest 32 pixels it would have too many.
            (ideogram, (4, 3), 4096**2, (4704, 3552)),
        ):
            with self.subTest(model=model.name, shape=shape, area=area):
                self.assertEqual(model.size_in_shape(shape, area), size)
                self.assertTrue(model.makes(size))

    def test_a_gated_model_names_its_page_before_it_downloads_anything_else(self):
        model = generation_models.named(IDEOGRAM)
        [gated, *others] = dict.fromkeys(source for source, _ in model.files.values())
        self.assertEqual(gated.repo, IDEOGRAM)
        self.assertNotIn(gated, others)
        url = f"https://huggingface.co/{IDEOGRAM}/resolve/main/model.safetensors"
        for status in (401, 403):
            request = httpx.Request("HEAD", url)
            refusal = GatedRepoError(
                "Access to it is restricted.",
                response=httpx.Response(status, request=request),
            )
            with (
                self.subTest(status=status),
                mock.patch.object(hub.Repository, "download", side_effect=refusal),
            ):
                code, events, _ = self.run_installer(IDEOGRAM, "prepare")
                self.assertEqual((code, events[-1]["kind"]), (1, "gated"))
                self.assertEqual(events[-1]["status"], status)
                self.assertIs(events[-1]["signed_in"], False)
                self.assertEqual(
                    events[-1]["page"], f"https://huggingface.co/{IDEOGRAM}"
                )
                said = events[-1]["message"]
                self.assertIn(f"open https://huggingface.co/{IDEOGRAM}, sign in", said)
                self.assertIn("then run 'hf auth login', or set HF_TOKEN", said)
        # Nothing is left behind, and no model is there.
        self.assertEqual(self.hub.downloads, [])
        self.assertEqual((blob_bytes(self.hub.cache), pins(self.hub.cache)), (0, []))
        self.assertFalse(self.link(IDEOGRAM).is_symlink())

    def test_ideogram_shares_the_text_encoder_of_qwen_image(self):
        self.install(QWEN)
        self.hub.downloads.clear()
        self.install(IDEOGRAM)
        self.assertEqual(
            {name.rsplit("/", 2)[0] for name in self.hub.downloads}, {IDEOGRAM}
        )

    def test_a_removal_leaves_what_an_installation_under_way_shares(self):
        """Whether the download has passed the shared file or not: it fetches it
        no second time, and ends with it."""
        shared, file = generation_models.named(VIDEO).files[TEXT_ENCODER]
        fetch = self.hub.fetch
        for turn in ("diffusion_models/", "vae/"):
            with self.subTest(turn=turn):
                self.install(PICTURE)
                self.hub.downloads.clear()

                def fetch_after_removal(repo_id, name, *arguments):
                    if name.startswith(turn) and self.link(PICTURE).is_symlink():
                        upstream.remove(models.Selection.of(self.models, PICTURE))
                    return fetch(repo_id, name, *arguments)

                with mock.patch.object(self.hub, "fetch", fetch_after_removal):
                    self.install(VIDEO)
                self.assertFalse(self.link(PICTURE).is_symlink())
                self.assertNotIn(f"{shared.repo}/{file}", self.hub.downloads)
                self.assertEqual(self.run_installer(VIDEO, "verify")[0], 0)
                # Its claim went with it, and the last removal frees all.
                self.assertEqual(
                    list((self.models / ".resolved").iterdir()),
                    [self.link(VIDEO).resolve()],
                )
                self.run_installer(VIDEO, "remove")
                self.assertEqual(blob_bytes(self.hub.cache), 0)

    def test_what_a_killed_installation_claimed_goes(self):
        self.install(VIDEO)
        entries = self.models / ".resolved"
        with assembly.claim(
            self.models, [(self.link(VIDEO) / TEXT_ENCODER).readlink()]
        ):
            [claim] = entries.glob(f"{models.ENTRY_STAGING}*")
            shutil.copytree(claim, entries / f"{models.ENTRY_STAGING}killed")
        self.run_installer(VIDEO, "remove")
        self.assertEqual(list(entries.iterdir()), [])
        self.assertEqual(blob_bytes(self.hub.cache), 0)

    def test_a_running_generation_keeps_its_model(self):
        self.install(VIDEO)
        _, held = assembly.hold(self.link(VIDEO))
        with held:
            status, [refused], _ = self.run_installer(VIDEO, "remove")
        self.assertEqual((status, refused["event"]), (1, "error"))
        self.assertEqual(self.run_installer(VIDEO, "remove")[0], 0)

    def test_a_model_goes_with_its_part_or_neither_does(self):
        for name in (VIDEO, REFERENCES):
            self.install(name)
        together = (VIDEO, "remove", "--with", REFERENCES)
        for name in (VIDEO, REFERENCES):
            _, held = assembly.hold(self.link(name))
            with held:
                status, [refused], _ = self.run_installer(*together)
            self.assertEqual(status, 1)
            self.assertTrue(refused["message"].startswith(f"{name} is in use"))
            for kept in (VIDEO, REFERENCES):
                self.assertEqual(self.run_installer(kept, "verify")[0], 0)
        freed = blob_bytes(self.hub.cache)
        status, events, _ = self.run_installer(*together)
        self.assertEqual((status, events), (0, [{"event": "removed", "bytes": freed}]))
        self.assertEqual((blob_bytes(self.hub.cache), pins(self.hub.cache)), (0, []))
        # One that is not there leaves the other.
        self.install(VIDEO)
        self.assertEqual(self.run_installer(*together)[0], 1)
        self.assertEqual(self.run_installer(VIDEO, "verify")[0], 0)

    def test_a_file_of_another_length_than_the_table_has_is_refused(self):
        """It would else be offered again and again, as one that is not here."""
        source, file = generation_models.named(QWEN).files[TEXT_ENCODER]
        self.sizes[source, file] += 1
        status, [refused], _ = self.run_installer(QWEN, "prepare")
        self.assertEqual((status, refused["kind"]), (1, None))
        self.assertIn(f"{file} of {source.repo} has", refused["message"])
        self.assertEqual(self.hub.downloads, [])

    def test_an_installation_reports_one_download(self):
        """Of the model's own repository, whichever repositories the files
        come from, with those it finds in the cache counted."""
        sizes = {
            path: (self.hub.remote / source.repo / source.revision / file)
            .stat()
            .st_size
            for path, (source, file) in generation_models.named(VIDEO).files.items()
        }
        whole = sum(sizes.values())
        for missing in (
            list(sizes),
            # Of the model's own repository, and of the one after it.
            ["denoiser/model.safetensors", "tokenizer/tokenizer.json"],
            ["adapter_2/model.safetensors", TEXT_ENCODER],
            ["tokenizer/tokenizer_config.json"],
        ):
            with self.subTest(missing=missing):
                link = self.link(VIDEO)
                if link.is_symlink():
                    for path in missing:
                        file = (link / path).readlink()
                        file.resolve().unlink()
                        file.unlink()
                status, events, _ = self.run_installer(
                    VIDEO, "prepare", "--json-progress"
                )
                self.assertEqual(status, 0)
                downloads = [event for event in events if event["event"] == "download"]
                self.assertEqual({event["repo"] for event in downloads}, {VIDEO})
                self.assertEqual({event["total"] for event in downloads}, {whole})
                done = [event["done"] for event in downloads]
                had = whole - sum(sizes[path] for path in missing)
                self.assertEqual((done[0], done[-1]), (had, whole))
                self.assertEqual(done, sorted(done))

    def test_a_download_is_told_apart_from_what_is_said(self):
        """To the stream it is given, as `splash generate --json` gives its
        stdout."""
        progress = io.StringIO()
        selection = models.Selection.of(self.models, VIDEO)
        with (
            mock.patch.multiple(hub, json_progress=False, json_output=None),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as said,
        ):
            diffusion.prepare(selection, progress)
        events = [json.loads(line) for line in progress.getvalue().splitlines()]
        self.assertEqual({event["event"] for event in events}, {"download"})
        self.assertEqual(events[-1]["done"], events[-1]["total"])
        self.assertIn("Installing", said.getvalue())
        self.assertNotIn('"download"', said.getvalue())

    def test_the_download_and_the_license_are_told_before_it_starts(self):
        with mock.patch.object(hub, "_available_bytes", lambda path: 0):
            status, [refused], lines = self.run_installer(VIDEO, "prepare")
        needed = sum(
            (self.hub.remote / source.repo / source.revision / file).stat().st_size
            for source, file in generation_models.named(VIDEO).files.values()
        )
        # The whole model's room is asked for before its first file.
        self.assertEqual(
            (status, refused["kind"], refused["needed"]), (1, "disk", needed)
        )
        self.assertEqual(self.hub.downloads, [])
        self.assertIn(f"{needed / 1e9:.2f} GB to download", lines[0])
        for named in ("European Union", "United Kingdom", "South Korea", "States"):
            self.assertIn(named, lines[0])
        self.assertIn(generation_models.named(VIDEO).license, lines[0])
        _, [told, *_] = self.install(QWEN)
        self.assertIn("for research and evaluation alone", told)
        self.assertNotIn("MiniMax", told)
        self.assertIn(generation_models.named(QWEN).license, told)

    def test_what_a_stopped_download_left_makes_room_before_the_first(self):
        """In any repository: the room for all is asked for ahead of the first."""
        partial = [
            self.hub.cache / hub.folder_name(repo) / "blobs/f0.1a.incomplete"
            for repo in ("lightx2v/Minimax-h3-Turbo", generation_models.QWEN.repo)
        ]
        for path in partial:
            path.parent.mkdir(parents=True)
            path.write_text("part")

        def available(_):
            self.assertFalse([path for path in partial if path.exists()])
            return 10**12

        with mock.patch.object(hub, "_available_bytes", available):
            self.install(VIDEO)

    def test_without_the_hub_a_model_installs_from_the_cache_or_says_why_not(self):
        self.hub.failure = httpx.ConnectError("no route")
        status, [refused], _ = self.run_installer(VIDEO, "prepare")
        self.assertEqual((status, refused["kind"]), (1, "offline"))
        self.hub.failure = None
        self.install(VIDEO)
        self.hub.failure = httpx.ConnectError("no route")
        file = (self.link(VIDEO) / TEXT_ENCODER).readlink()
        self.link(VIDEO).unlink()
        self.hub.requests.clear()
        outcome, [told, *_] = self.install(VIDEO)
        self.assertEqual(outcome, upstream.UPDATED)
        self.assertIn(f"{VIDEO}: all its files are downloaded already.", told)
        # Of its repositories only the first waited for the Hub.
        self.assertEqual(len(self.hub.requests), 1)
        file.unlink()
        status, [refused], told = self.run_installer(VIDEO, "prepare")
        self.assertEqual((status, refused["kind"]), (1, "offline"))
        self.assertEqual(told, [])
        self.assertIn(
            f"the Hub cache lacks text_encoders/{file.name}", refused["message"]
        )

    def test_the_launch_installs_what_the_cache_holds_whole(self):
        for name in (VIDEO, PICTURE):
            self.install(name)
        ((self.link(PICTURE) / "denoiser/model.safetensors").readlink()).unlink()
        for name in (VIDEO, PICTURE):
            self.link(name).unlink()
        self.hub.requests.clear()
        self.engine.reset_mock()
        with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
            cached.install_cached(self.models)
            # The engine is asked about no other model: the app does this at each start.
            self.assertEqual(self.engine.call_count, 1)
            self.assertEqual(models.selection_links(self.models), [self.link(VIDEO)])
            self.assertTrue(cached.present(self.link(VIDEO)))
            # Installed, it is left as it is.
            with mock.patch.object(diffusion, "prepare") as prepare:
                cached.install_cached(self.models)
        self.assertNotIn(VIDEO, [call.args[0].model for call in prepare.call_args_list])
        self.assertEqual(self.hub.requests, [])

    def test_what_language_models_records_gain_leaves_these_alone(self):
        self.install(VIDEO)
        before = (self.link(VIDEO) / "model.json").read_bytes()
        with contextlib.redirect_stdout(io.StringIO()):
            upstream.bring_records_current(self.models)
            with mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True):
                cached.install_cached(self.models)
        self.assertEqual((self.link(VIDEO) / "model.json").read_bytes(), before)
        self.assertEqual(models.selection_links(self.models), [self.link(VIDEO)])

    def test_a_record_of_another_shape_is_refused(self):
        self.install(VIDEO)
        link = self.link(VIDEO)
        record = json.loads((link / "model.json").read_text())
        for change in (
            {"surplus": ""},
            {"reasoning": None},
            {"sources": {"tokenizer": record["sources"]["tokenizer"]}},
        ):
            changed = self.root / "copy"
            changed.mkdir(exist_ok=True)
            (changed / "model.json").write_text(json.dumps(record | change))
            with self.assertRaisesRegex(models.ModelError, "invalid resolved model"):
                assembly.verify(changed)


if __name__ == "__main__":
    unittest.main()
