"""What a workflow of ComfyUI's lacks, and its download, from the made-up Hub."""

import contextlib
import errno
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
from huggingface_hub.errors import GatedRepoError

from dev.tests.generation_fixtures import publish
from dev.tests.installer_fixtures import FakeHub
from dev.tests.server_fixtures import keep_stop_signals
from install import comfyui, comfyui_models, diffusion, generation_models, hub, models

QWEN = generation_models.named("Comfy-Org/Qwen-Image-2.1:Turbo")
IDEOGRAM = generation_models.named("ideogram-ai/Ideogram-4.6-dev-Comfy")
VIDEO = generation_models.named("Comfy-Org/MiniMax-H3")
ROLES = "denoiser", "text_encoder", "pixels"


def file(model, role):
    return model.with_steps(*model.steps).files[f"{role}/model.safetensors"]


def name(model, role):
    return Path(file(model, role)[1]).name


class ComfyUIModelsTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        keep_stop_signals(self)
        self.root = Path(temporary.name).resolve()
        self.models = self.root / "models"
        self.hub = FakeHub(self, self.root / "hub")
        self.sizes = publish(
            self.hub, *(model.name for model in generation_models.MODELS)
        )
        for patch in (
            mock.patch.object(models, "run_engine"),
            mock.patch.object(diffusion, "_sizes", lambda: self.sizes),
            mock.patch.object(hub, "_available_bytes", lambda _: 10**9),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def run_script(self, does, missing, here=()):
        """Its status and its events."""
        names = json.dumps({"missing": list(missing), "here": list(here)})
        with (
            mock.patch.object(hub, "json_progress", False),
            mock.patch("huggingface_hub.utils.disable_progress_bars"),
            contextlib.redirect_stdout(io.StringIO()) as said,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            status = comfyui_models.main(["--models", str(self.models), does, names])
        lines = said.getvalue().splitlines()
        return status, [json.loads(line) for line in lines if line.startswith("{")]

    def wanting(self, *names, **more):
        status, [asked, listed] = self.run_script("wanting", *names, **more)
        self.assertEqual((status, listed["event"]), (0, "folders"))
        self.assertEqual(asked.pop("event"), "wanting")
        return asked["download"]

    def fetch(self, *names, **more):
        """How a download went: what was asked, the bytes that each model took, and the
        folders for the lists."""
        status, events = self.run_script("fetch", *names, **more)
        self.assertEqual(status, 0, events)
        asked, *between, listed = events
        parts = []
        for event in between:
            if event["event"] == "part":
                parts.append(event["bytes"])
                before = None
            else:
                before = event["done"] if before is None else before
                last = event["total"] - before
                self.assertEqual(last, parts[-1])
        self.assertEqual(sum(parts), asked["download"]["bytes"])
        return asked["download"], parts, listed["folders"]

    def size(self, files):
        return sum(self.sizes[each] for each in set(files))

    def lists(self, folders, kind):
        return {path.name for each in folders[kind] for path in Path(each).iterdir()}

    def test_a_workflow_that_lacks_a_whole_model_is_offered_all_of_it(self):
        lacks = [name(QWEN, role) for role in ROLES]
        asked = self.wanting(lacks)
        self.assertEqual((asked["title"], asked["left"]), (QWEN.title, []))
        self.assertEqual(asked["bytes"], self.size(QWEN.files.values()))
        self.assertEqual(
            asked["licenses"],
            [{"title": QWEN.title, "notice": QWEN.family.notice, "url": QWEN.license}],
        )
        self.assertEqual(self.hub.requests, [])  # and nothing is there yet

        said, fetched, folders = self.fetch(lacks)
        self.assertEqual((said, fetched), (asked, [asked["bytes"]]))
        self.assertTrue(
            diffusion.installed(models.Selection.of(self.models, QWEN.name))
        )
        kinds = map(comfyui_models.KINDS.get, ROLES)
        for lacked, kind in zip(lacks, kinds, strict=True):
            self.assertIn(lacked, self.lists(folders, kind))
        # What the launcher lists is that too.
        self.assertEqual(comfyui_models.names(self.models), [QWEN.name])
        self.assertEqual(comfyui_models.folders(self.models), folders)
        comfyui.write_paths(self.root / "paths", folders)
        listed = json.loads((self.root / "paths").read_text())["splash"]
        self.assertEqual(listed["vae"], "\n".join(folders["vae"]))

    def test_the_adapter_of_other_steps_comes_with_the_model_or_after_it(self):
        lacks = [name(QWEN, "adapter_4"), name(QWEN, "distillation")]
        in_four = QWEN.with_steps(4).files.values()
        whole = [name(QWEN, role) for role in ROLES]
        self.assertEqual(self.wanting(whole + lacks)["bytes"], self.size(in_four))
        self.fetch(whole)
        later = set(in_four) - set(QWEN.files.values())
        self.assertEqual(self.fetch(lacks, whole)[1], [self.size(later)])
        self.assertTrue(
            diffusion.installed(models.Selection.of(self.models, QWEN.name), 4)
        )

    def test_a_workflow_with_files_of_its_users_own_is_given_the_others_alone(self):
        """One from the user's own folder, or another one in the place of Splash's."""
        for here in ([name(VIDEO, "denoiser")], [name(VIDEO, "denoiser"), "own.pt"]):
            with self.subTest(here=here):
                lacks = [name(VIDEO, "pixels"), name(VIDEO, "adapter_4")]
                alone = file(VIDEO, "pixels"), file(VIDEO, "adapter_4")
                self.assertEqual(self.wanting(lacks, here)["bytes"], self.size(alone))
        _, fetched, folders = self.fetch(lacks, here)
        self.assertEqual(fetched, [self.size(alone)])
        self.assertEqual(comfyui_models.names(self.models), [])
        self.assertIn(lacks[0], self.lists(folders, "vae"))
        self.assertIn(lacks[1], self.lists(folders, "loras"))
        # Listed at the next start, and not asked for again.
        self.assertEqual(comfyui_models.folders(self.models), folders)
        self.assertEqual(self.wanting(lacks, here)["bytes"], 0)

    def test_only_the_file_of_a_denoiser_says_which_model_it_is(self):
        """Many repositories have an autoencoder of these names."""
        shared = [name(IDEOGRAM, "pixels"), name(IDEOGRAM, "text_encoder")]
        self.assertIsNone(self.wanting(shared, ["flux-2.safetensors"]))
        self.assertIsNone(self.wanting(["other.safetensors"], [name(QWEN, "denoiser")]))
        status, [asked, _] = self.run_script("fetch", shared, ["flux-2.safetensors"])
        self.assertEqual((status, asked["download"]), (0, None))
        self.assertEqual(self.hub.downloads, [])
        asked = self.wanting(shared, [name(IDEOGRAM, "denoiser")])
        self.assertEqual(asked["title"], IDEOGRAM.title)

    def test_the_files_may_be_of_either_weights(self):
        """As ComfyUI's own workflows mix them."""
        exact = generation_models.named(f"{QWEN.name}-BF16")
        for one, other in ((QWEN, exact), (exact, QWEN)):
            with self.subTest(denoiser=one.name):
                mixed = [
                    file(one, "denoiser"),
                    file(other, "text_encoder"),
                    file(one, "pixels"),
                ]
                lacks = [Path(name).name for _, name in mixed]
                asked = self.wanting(lacks)
                self.assertEqual(asked["bytes"], self.size(mixed))
                self.assertEqual((asked["title"], asked["left"]), (QWEN.title, []))
        _, _, folders = self.fetch(lacks)
        self.assertIn(lacks[1], self.lists(folders, "text_encoders"))
        self.assertEqual(comfyui_models.names(self.models), [])
        # Beside its denoiser, which is here, the other weights' file is known too.
        encoder = name(exact, "text_encoder")
        asked = self.wanting([encoder], [name(QWEN, "denoiser")])
        self.assertEqual(asked["left"], [])

    def test_all_the_models_of_a_workflow_come_in_one_download(self):
        lacks = [name(m, role) for m in (QWEN, IDEOGRAM, VIDEO) for role in ROLES]
        lacks = [*dict.fromkeys(lacks)]  # two of them share a text encoder
        whole = {file for m in (QWEN, IDEOGRAM, VIDEO) for file in m.files.values()}
        asked, parts, _ = self.fetch(lacks)
        self.assertEqual(asked["title"], "Ideogram-4.6, MiniMax-H3, Qwen-Image-2.1")
        self.assertEqual(asked["bytes"], self.size(whole))
        self.assertEqual(len(parts), 3)
        self.assertEqual(
            {each["title"]: each["url"] for each in asked["licenses"]},
            {model.title: model.license for model in (QWEN, IDEOGRAM, VIDEO)},
        )
        page = f"https://huggingface.co/{IDEOGRAM.name}"
        self.assertEqual(asked["accept"], [{"title": IDEOGRAM.title, "page": page}])
        # Two models of one repository have one license.
        references = generation_models.named("Comfy-Org/MiniMax-H3:Ref2VA")
        both = [name(m, "denoiser") for m in (VIDEO, references)]
        [license] = self.wanting(both)["licenses"]
        self.assertEqual(license["title"], "MiniMax-H3, MiniMax-H3 from pictures")
        names = {model.name for model in (QWEN, IDEOGRAM, VIDEO)}
        self.assertEqual(set(comfyui_models.names(self.models)), names)

    def test_what_splash_does_not_have_is_said_before(self):
        lacks = ["upscaler.safetensors", name(QWEN, "denoiser"), "a style.safetensors"]
        asked = self.wanting(lacks)
        self.assertEqual(asked["left"], ["a style.safetensors", "upscaler.safetensors"])
        self.assertEqual(asked["bytes"], self.size([file(QWEN, "denoiser")]))

    def test_a_gated_repository_is_asked_before_any_file_is_fetched(self):
        """Whether the model comes whole, or with some of its files, or beside others."""
        target = IDEOGRAM.sources["target"].repo
        for lacks in (
            [name(IDEOGRAM, role) for role in ROLES],
            [name(IDEOGRAM, "text_encoder"), name(IDEOGRAM, "denoiser")],
            [name(m, role) for m in (QWEN, IDEOGRAM) for role in ROLES],
        ):
            self.hub.requests.clear()
            self.hub.downloads.clear()
            self.fetch(lacks)
            self.assertTrue(self.hub.downloads[0].startswith(target), lacks)
            shutil.rmtree(self.hub.cache)
            shutil.rmtree(self.models, ignore_errors=True)

    def test_what_was_downloaded_since_is_listed_without_a_question(self):
        lacks = [name(QWEN, role) for role in ROLES]
        self.fetch(lacks)
        _, [asked, listed] = self.run_script("wanting", lacks)
        self.assertEqual(asked["download"]["bytes"], 0)
        self.assertIn(lacks[0], self.lists(listed["folders"], "diffusion_models"))

    def test_the_models_in_the_lists_are_named_whoever_downloaded_them(self):
        self.assertEqual(comfyui_models.names(self.models), [])
        self.fetch([name(QWEN, role) for role in ROLES])
        self.assertEqual(comfyui_models.names(self.models), [QWEN.name])
        # Another tool's download, which Splash has not installed.
        models.selection_link(self.models, QWEN.name).unlink()
        self.assertEqual(comfyui_models.names(self.models), [QWEN.name])
        # A denoiser alone runs no workflow.
        diffusion.cached(*file(QWEN, "text_encoder")).resolve().unlink()
        self.assertEqual(comfyui_models.names(self.models), [])

    def test_what_cannot_be_read_in_the_cache_is_not_there(self):
        """As a cache made with sudo has it: ComfyUI opens all the same."""
        lacks = [name(QWEN, role) for role in ROLES]
        self.fetch(lacks)
        source, _ = file(QWEN, "denoiser")
        snapshot = hub.snapshot(source.repo, source.revision)
        snapshot.chmod(0)
        self.addCleanup(snapshot.chmod, 0o755)
        self.assertEqual(comfyui_models.folders(self.models), {})
        self.assertGreater(self.wanting(lacks)["bytes"], 0)

    def test_why_a_download_fails_is_told_by_its_kind(self):
        lacks = [name(IDEOGRAM, role) for role in ROLES]
        page = f"https://huggingface.co/{IDEOGRAM.name}"
        with mock.patch.object(hub, "_available_bytes", lambda _: 5):
            status, [*_, refused] = self.run_script("fetch", lacks)
        self.assertEqual((status, refused["kind"]), (1, "disk"))
        self.assertEqual(refused["needed"], self.wanting(lacks)["bytes"])
        self.hub.failure = httpx.ConnectError("no route")
        status, [*_, refused] = self.run_script("fetch", lacks)
        self.assertEqual((status, refused["kind"]), (1, "offline"))
        self.hub.failure = None
        request = httpx.Request("HEAD", f"{page}/resolve/main/model.safetensors")
        self.hub.download_failure = GatedRepoError(
            "Access to it is restricted.",
            response=httpx.Response(403, request=request),
        )
        # The whole model, and a file of it alone.
        for some in (lacks, lacks[:1]):
            status, events = self.run_script("fetch", some)
            self.assertEqual((status, events[-1]["kind"]), (1, "gated"))
            self.assertEqual(events[-1]["page"], page)
        # Before there is a question, too.
        full = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(comfyui_models, "folders", side_effect=full):
            for does in ("wanting", "fetch"):
                status, events = self.run_script(does, ["other.safetensors"])
                self.assertEqual((status, events[-1]["kind"]), (1, "disk"))

    def test_what_the_app_has_downloaded_is_listed_though_the_hub_refuses(self):
        lacks = [name(IDEOGRAM, role) for role in ROLES]
        self.fetch(lacks)
        self.hub.failure = httpx.ConnectError("no route")
        self.hub.requests.clear()
        status, [asked, listed] = self.run_script("fetch", lacks)
        self.assertEqual((status, listed["event"]), (0, "folders"))
        asked = asked["download"]
        self.assertEqual((asked["title"], asked["bytes"]), (IDEOGRAM.title, 0))
        self.assertIn(lacks[0], self.lists(listed["folders"], "diffusion_models"))
        self.assertEqual(self.hub.requests, [])
