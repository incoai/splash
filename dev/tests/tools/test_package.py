import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dev.tools import package, package_brew, publish_test
from install import paths


def write_distribution(path, names):
    """A stand-in for the standalone Python's archive, holding empty files."""
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            archive.addfile(tarfile.TarInfo(name), io.BytesIO())


def write_source(root):
    """A source tree holding the files stage_runtime copies, and none of the
    optional engine files."""
    for folder, names in (*package.SOURCE_FOLDERS, ("build", package.ENGINE_FILES)):
        (root / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            (root / folder / name).write_text("fixture")
    for name in package.LICENSE_FILES:
        (root / name).write_text("license")


class PackageTests(unittest.TestCase):
    def test_build_needs_no_hub_access_and_never_ships_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder, names in (
                *package.SOURCE_FOLDERS,
                ("build", ("splash", "splash.metallib")),
            ):
                (root / folder).mkdir(parents=True)
                for name in names:
                    (root / folder / name).write_text("fixture")
            for name in package.LICENSE_FILES:
                (root / name).write_text("fixture")
            (root / "install/download-token").write_text("hf_legacycredential")
            cached = root / "build/release/python-runtime.tar.gz"
            cached.parent.mkdir()
            write_distribution(cached, ("python/bin/python3",))
            for version, environment in (
                ("public", {}),
                ("private", {"HF_TOKEN": "hf_testcredential"}),
            ):
                with (
                    self.subTest(version=version),
                    mock.patch.object(package, "ROOT", root),
                    mock.patch.object(package, "PYTHON_SHA256", package.digest(cached)),
                    mock.patch.object(
                        package.subprocess,
                        "run",
                        return_value=subprocess.CompletedProcess([], 0, ""),
                    ) as run,
                    mock.patch.object(
                        package.urllib.request,
                        "urlopen",
                        side_effect=AssertionError("unexpected network access"),
                    ),
                    mock.patch.dict(os.environ, environment, clear=True),
                    mock.patch("sys.stdout"),
                ):
                    package.main(["--version", version, "--macos-min", "26.4"])
                self.assertEqual(run.call_count, 7)
                with tarfile.open(
                    root / f"dist/splash-{version}-arm64-macos26.tar.gz"
                ) as archive:
                    for member in archive.getmembers():
                        self.assertNotIn("download-token", member.name)
                        if member.isfile():
                            content = archive.extractfile(member).read()
                            self.assertNotIn(b"hf_legacycredential", content)
                            self.assertNotIn(b"hf_testcredential", content)

    def test_the_archive_records_the_checkout_it_is_built_from(self):
        # Its commit and whether it was clean, which make release-app checks
        # of the archive it carries: one built with an edit, since stashed,
        # or with an untracked source the build takes (the Makefile's
        # wildcards), whatever git's configuration hides of them, is not
        # taken for its commit's.
        isolated = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.dict(os.environ, isolated),
        ):
            root = Path(temporary)
            write_source(root)
            (root / ".gitignore").write_text("build/\ndist/\n")
            git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
            for arguments in (["init", "-q"], ["add", "."], ["commit", "-qm", "One"]):
                subprocess.run(
                    git + arguments, cwd=root, check=True, capture_output=True
                )
            head = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            cached = root / "build/release/python-runtime.tar.gz"
            cached.parent.mkdir()
            write_distribution(cached, ("python/bin/python3",))
            run = subprocess.run

            def build(command, **options):
                # git answers; the build's own steps are left out.
                if command[0] == "git":
                    return run(command, **options)
                return subprocess.CompletedProcess(command, 0)

            # A checksum already carried by an earlier release. Rebuilding
            # the same version must leave its copy alone.
            saved = root / "dist/saved"
            saved.parent.mkdir()
            saved.write_text("earlier checksum\n")
            digest = saved.parent / "splash-1.5.0-arm64-macos26.tar.gz.sha256"
            digest.hardlink_to(saved)
            for version, edited, untracked in (
                ("1.5.0", False, False),
                ("1.5.1", True, False),
                ("1.5.2", False, True),
            ):
                if edited:
                    (root / "server/server.py").write_text("edited")
                if untracked:
                    subprocess.run(
                        ["git", "checkout", "-q", "server/server.py"],
                        cwd=root,
                        check=True,
                    )
                    subprocess.run(
                        ["git", "config", "status.showUntrackedFiles", "no"],
                        cwd=root,
                        check=True,
                    )
                    (root / "runtime/metal/kernels/decode").mkdir(parents=True)
                    (root / "runtime/metal/kernels/decode/extra.metal").write_text("")
                with (
                    self.subTest(version=version),
                    mock.patch.object(package, "ROOT", root),
                    mock.patch.object(package, "PYTHON_SHA256", package.digest(cached)),
                    mock.patch.object(package.subprocess, "run", side_effect=build),
                    mock.patch("sys.stdout"),
                ):
                    package.main(["--version", version, "--macos-min", "26.4"])
                name = package.archive_name(version, "26.4")
                self.assertEqual(saved.read_text(), "earlier checksum\n")
                self.assertEqual(
                    (root / f"dist/{name}.tar.gz.sha256").read_text().strip(),
                    package.digest(root / f"dist/{name}.tar.gz"),
                )
                with tarfile.open(root / f"dist/{name}.tar.gz") as archive:
                    built = json.load(archive.extractfile(f"{name}/release.json"))
                clean = not (edited or untracked)
                self.assertEqual(
                    built, {"version": version, "commit": head, "clean": clean}
                )

    def test_release_has_only_runtime_files_and_excludes_credentials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            stage = Path(temporary) / "stage"
            stage.mkdir()
            for folder, names in (
                ("install", package.INSTALL_FILES),
                ("server", package.SERVER_FILES),
                ("server/dialects", package.DIALECT_FILES),
                ("server/chat-assets", package.CHAT_ASSET_FILES),
                ("runtime/clef", package.CLEF_FILES),
                ("build", (*package.ENGINE_FILES, *package.OPTIONAL_ENGINE_FILES)),
            ):
                (root / folder).mkdir(parents=True)
                for name in names:
                    (root / folder / name).write_text("fixture")
            for name in package.LICENSE_FILES:
                (root / name).write_text("license")
            completions = root / "install/completions"
            completions.mkdir()
            completion_names = {
                "models",
                "_splash",
                "splash.bash",
                "splash.fish",
            }
            for name in completion_names:
                (completions / name).write_text(f"fixture {name}\n")
            (completions / "models").chmod(0o755)
            (completions / "private-junk").write_text("must not ship")
            (root / "install/private-junk").write_text("must not ship")
            (root / "server/local.log").write_text("must not ship")
            (root / "server/chat-assets/private-junk").write_text("must not ship")
            (root / "runtime/clef/private-junk").write_text("must not ship")
            (root / "runtime/clef/test_model.py").write_text("must not ship")
            (root / "runtime/clef/model.safetensors").write_text("must not ship")
            (root / "runtime/clef/joint_head.safetensors").write_text("must not ship")
            token = root / "install/download-token"
            token.write_text("hf_testdistributiontoken")
            with mock.patch.object(package, "ROOT", root):
                package.stage_runtime(stage, "test")
            self.assertEqual(
                {p.name for p in stage.iterdir()},
                {
                    "install",
                    "server",
                    "engine",
                    "runtime",
                    "LICENSE",
                    "THIRD_PARTY_NOTICES",
                    "release.json",
                },
            )
            self.assertEqual(
                {p.name for p in (stage / "install").iterdir()},
                {*package.INSTALL_FILES, "completions"},
            )
            shipped = stage / "install/completions"
            self.assertEqual({p.name for p in shipped.iterdir()}, completion_names)
            self.assertEqual((shipped / "models").stat().st_mode & 0o777, 0o755)
            for name in completion_names:
                self.assertEqual(
                    (shipped / name).read_bytes(), (completions / name).read_bytes()
                )
            self.assertEqual(
                {p.name for p in (stage / "server").iterdir()},
                {*package.SERVER_FILES, "dialects", "chat-assets"},
            )
            self.assertEqual(
                {p.name for p in (stage / "server/dialects").iterdir()},
                set(package.DIALECT_FILES),
            )
            self.assertEqual(
                {p.name for p in (stage / "engine").iterdir()},
                {*package.ENGINE_FILES, *package.OPTIONAL_ENGINE_FILES},
            )
            assets = stage / "server/chat-assets"
            self.assertEqual(
                {p.name for p in assets.iterdir()}, set(package.CHAT_ASSET_FILES)
            )
            for name in package.CHAT_ASSET_FILES:
                self.assertEqual(
                    (assets / name).read_bytes(),
                    (root / "server/chat-assets" / name).read_bytes(),
                )
            self.assertTrue((stage / "server/clef.py").is_file())
            self.assertTrue((stage / "server/clef_images.py").is_file())
            self.assertEqual(
                {p.name for p in (stage / "runtime").iterdir()},
                {"clef"},
            )
            clef = stage / "runtime/clef"
            self.assertEqual(
                {p.name for p in clef.iterdir()},
                {
                    "checkpoint.py",
                    "head.py",
                    "tokenizer.py",
                    "worker.py",
                    "requirements.txt",
                },
            )
            for name in package.CLEF_FILES:
                self.assertEqual(
                    (clef / name).read_bytes(),
                    (root / "runtime/clef" / name).read_bytes(),
                )
            for name in (
                "test_model.py",
                "model.safetensors",
                "joint_head.safetensors",
                "private-junk",
            ):
                self.assertFalse((clef / name).exists())
            self.assertNotIn(
                "hf_testdistributiontoken", (stage / "release.json").read_text()
            )
            self.assertFalse((stage / "install/model-catalog.json").exists())
            self.assertNotIn(
                "catalog_sha256", json.loads((stage / "release.json").read_text())
            )

    def test_release_without_the_host_step_library_ships_the_engine(self):
        # A Metal compiler that refuses host_step.metal leaves no
        # host-step.metallib (Makefile); the release ships without it, and the
        # engine runs awake host steps without the spin, with a warning
        # (metal_backend_test.mm, hostStepSpinFallsBack).
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            stage = Path(temporary) / "stage"
            stage.mkdir()
            write_source(root)
            with mock.patch.object(package, "ROOT", root):
                package.stage_runtime(stage, "test")
            self.assertEqual(
                {p.name for p in (stage / "engine").iterdir()},
                set(package.ENGINE_FILES),
            )
            self.assertEqual(
                json.loads((stage / "release.json").read_text())["version"], "test"
            )

    def test_runtime_keeps_the_interpreter_no_script_and_its_own_bytecode(self):
        # The release archive and Splash.app ship the stage as it is: neither
        # filters it, and the app's signature seals it.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "source"
            stage = Path(temporary) / "stage"
            stage.mkdir()
            write_source(root)
            cached = root / "build/release/python-runtime.tar.gz"
            cached.parent.mkdir()
            library = "python/lib/python3.13"
            write_distribution(
                cached,
                (
                    "python/bin/python3",
                    "python/bin/python3.13",
                    "python/bin/python3.13-config",
                    "python/bin/pip3",
                    f"{library}/os.py",
                    f"{library}/__pycache__/os.cpython-313.pyc",
                ),
            )

            compile_for_real = subprocess.run

            def run(command, **options):
                # pip installs a console script naming the stage, and its own
                # run leaves bytecode.
                if "pip" in command:
                    (stage / "python/bin/hf").write_text(
                        f"#!{stage}/python/bin/python3\n"
                    )
                    cache = stage / library / "site-packages/pip/__pycache__"
                    cache.mkdir(parents=True)
                    (cache / "__init__.cpython-313.pyc").write_bytes(b"")
                # The compiler runs, with this interpreter for the stage's.
                if "compileall" in command:
                    return compile_for_real([sys.executable, *command[1:]], **options)
                return subprocess.CompletedProcess(command, 0)

            with (
                mock.patch.object(package, "ROOT", root),
                mock.patch.object(package, "PYTHON_SHA256", package.digest(cached)),
                mock.patch.object(package.subprocess, "run", side_effect=run) as runs,
            ):
                package.build_runtime(stage, "test")
            self.assertEqual(
                {p.name for p in (stage / "python/bin").iterdir()},
                {"python3", "python3.13"},
            )
            self.assertTrue((stage / library / "os.py").is_file())
            # The bytecode the stage holds is its sources' alone, compiled
            # anew, each checked by no time stamp or hash (flags 0b01), which
            # an installer's copy would otherwise make stale.
            self.assertEqual(
                {
                    pyc: int.from_bytes(pyc.read_bytes()[4:8], "little")
                    for pyc in stage.rglob("*.pyc")
                },
                {
                    Path(importlib.util.cache_from_source(source)): 0b01
                    for source in stage.rglob("*.py")
                },
            )
            # pip installs every pin into the stage, whatever the build Mac's
            # user site-packages hold, and the smoke tests run the stage as
            # Splash does, without them and writing no bytecode.
            pip, *smoke, _ = (call.args[0] for call in runs.call_args_list)
            self.assertEqual(pip[1:5], ["-s", "-m", "pip", "install"])
            self.assertEqual(len(smoke), 3)
            for command in smoke:
                self.assertIn("-B", command)
                self.assertTrue({"-I", "-s"} & set(command), command)

    def test_every_installer_and_server_module_and_the_suggested_models_ship(self):
        # The packaged launcher, installer and server import these by module
        # name, some only on the path that needs them, and the app and shell
        # completion read the suggested models.
        self.assertTrue((package.ROOT / "install/suggested-models.tsv").exists())
        shipped = dict(package.SOURCE_FOLDERS)
        for top in ("install", "server"):
            for pattern in ("*.py", "*.tsv"):
                for path in (package.ROOT / top).rglob(pattern):
                    folder = path.parent.relative_to(package.ROOT).as_posix()
                    with self.subTest(path=f"{folder}/{path.name}"):
                        self.assertIn(path.name, shipped.get(folder, ()))
        # runtime/clef's worker modules ship the same way, by the folder
        # SOURCE_FOLDERS names for them. test_model.py is a development
        # script beside them and the one module there that must not ship;
        # checkpoint weights beside them likewise stay out of the stage, as
        # the staged-release test above plants and asserts.
        self.assertNotIn("test_model.py", shipped.get("runtime/clef", ()))
        for path in (package.ROOT / "runtime/clef").rglob("*.py"):
            if path.name == "test_model.py":
                continue
            folder = path.parent.relative_to(package.ROOT).as_posix()
            with self.subTest(path=f"{folder}/{path.name}"):
                self.assertIn(path.name, shipped.get(folder, ()))

    def test_the_installer_names_the_archive_make_package_builds(self):
        macos_min = re.search(
            r"^MACOS_MIN_VERSION := (\S+)$",
            (package.ROOT / "Makefile").read_text(),
            re.MULTILINE,
        )[1]
        self.assertIn(
            f'name="{package.archive_name("$version", macos_min)}"',
            (package.ROOT / "dev/tools/install.sh").read_text(),
        )

    def test_packaged_paths_keep_user_data_outside_versioned_prefix(self):
        source = Path(paths.__file__).read_text()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(Path, "home", return_value=root / "home"):
                results = []
                for version in ("1", "2"):
                    prefix = (root / version).resolve()
                    prefix.mkdir()
                    (prefix / "release.json").write_text("{}")
                    namespace = {"__file__": str(prefix / "install/paths.py")}
                    exec(compile(source, "paths.py", "exec"), namespace)
                    self.assertTrue(namespace["PACKAGED"])
                    self.assertEqual(namespace["BINARY"], prefix / "engine/splash")
                    self.assertEqual(namespace["PYTHON"], prefix / "python/bin/python3")
                    results.append((namespace["MODELS"], namespace["RUNTIME"]))
                self.assertEqual(results[0], results[1])
                self.assertTrue(results[0][0].is_relative_to(root / "home"))

    def test_bottle_trust_is_local_to_the_temporary_formula(self):
        for supports_trust in (True, False):
            with (
                self.subTest(supports_trust=supports_trust),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                (root / "splash.rb").write_text("fixture")
                (root / "Formula").mkdir()
                calls = []
                configs = set()

                def run(command, *, env, **kwargs):
                    _, action, *args = command
                    configs.add(Path(env["XDG_CONFIG_HOME"]))
                    calls.append((action, *args))
                    if action == "info":
                        raise RuntimeError("stop before install")
                    output = str(root)
                    if action == "commands":
                        output = "install\ntrust\n" if supports_trust else "install\n"
                    return subprocess.CompletedProcess(command, 0, stdout=output)

                with mock.patch.object(package_brew.subprocess, "run", run):
                    with self.assertRaisesRegex(RuntimeError, "stop before install"):
                        package_brew.main(
                            ["check", "--version", "1.8.1", "--dist", tmp]
                        )
                (config,) = configs
                self.assertFalse(config.exists())
                self.assertEqual(calls[-1][0], "untap")
                tap = calls[-1][1]
                self.assertTrue(tap.startswith("splash-check/package-"))
                trusts = [call for call in calls if call[0] == "trust"]
                expected = (
                    [("trust", "--formula", f"{tap}/splash")] if supports_trust else []
                )
                self.assertEqual(trusts, expected)

    def test_formula_invokes_bundled_runtime_without_build_or_dependency_install(self):
        text = package.formula(
            "1.0", "https://example.org/release.tar.gz", "a" * 64, "26.4"
        )
        self.assertIn("depends_on macos: :tahoe", text)
        self.assertIn("depends_on SplashMacOSRequirement", text)
        self.assertIn(
            'satisfy(build_env: false) { OS.mac? && MacOS.full_version >= "26.4" }',
            text,
        )
        self.assertLess(
            text.index("satisfy(build_env: false)"), text.index("def install")
        )
        self.assertIn('/python/bin/python3" -s -u "', text)
        self.assertIn("install/launcher.py", text)
        self.assertNotIn("make", text)
        self.assertNotIn("pip install", text)
        self.assertNotIn("download-token", text)
        self.assertIn('"$@"', text)
        self.assertIn('chmod 0755, bin/"splash"', text)

    @unittest.skipUnless(shutil.which("ruby"), "Ruby is needed to exercise the formula")
    def test_formula_checks_minimum_os_without_running_install(self):
        driver = r"""
require "rubygems/version"
class Requirement
  def self.fatal(*args); end
  def self.satisfy(build_env:, &block)
    raise "must not require build tools" if build_env
    define_singleton_method(:check, &block)
  end
end
class Formula
  [:desc, :homepage, :url, :version, :sha256, :license, :depends_on, :test].each do |name|
    define_singleton_method(name) { |*args, &block| }
  end
end
module OS
  def self.mac?; ENV.fetch("TEST_MAC") == "1"; end
end
module MacOS
  class Version < Gem::Version
    def >=(other); super(Gem::Version.new(other)); end
  end
  def self.full_version; Version.new(ENV.fetch("TEST_VERSION")); end
end
eval STDIN.read
puts SplashMacOSRequirement.check
"""
        formula = package.formula(
            "1.0", "https://example.org/a.tar.gz", "a" * 64, "26.4"
        )
        for mac, version, allowed in (
            (True, "26.3", False),
            (True, "26.4", True),
            (True, "26.10", True),
            (True, "27.0", True),
            (False, "27.0", False),
        ):
            with self.subTest(mac=mac, version=version):
                result = subprocess.run(
                    ["ruby", "-e", driver],
                    input=formula,
                    text=True,
                    capture_output=True,
                    check=True,
                    env={
                        **os.environ,
                        "TEST_MAC": str(int(mac)),
                        "TEST_VERSION": version,
                    },
                )
                self.assertEqual(result.stdout.strip(), str(allowed).lower())

    @unittest.skipUnless(shutil.which("ruby"), "Ruby is needed to exercise the formula")
    def test_formula_completion_links_survive_upgrading_an_existing_keg(self):
        with tempfile.TemporaryDirectory(prefix="splash formula ") as temporary:
            root = Path(temporary)
            brew = root / "homebrew prefix"
            previous = brew / "Cellar/splash/old"
            prefix = brew / "Cellar/splash/new"
            opt = brew / "opt/splash"
            opt.parent.mkdir(parents=True)
            opt.symlink_to(previous)
            completion_entries = (
                ("share/zsh/site-functions/_splash", "_splash"),
                ("etc/bash_completion.d/splash", "splash.bash"),
                ("share/fish/vendor_completions.d/splash.fish", "splash.fish"),
            )
            old_assets = previous / "libexec/install/completions"
            old_assets.mkdir(parents=True)
            for entry, asset in completion_entries:
                (old_assets / asset).write_text(f"old {asset}\n")
                old_entry = previous / entry
                old_entry.parent.mkdir(parents=True)
                old_entry.symlink_to(
                    os.path.relpath(old_assets / asset, old_entry.parent)
                )
                linked = brew / entry
                linked.parent.mkdir(parents=True)
                linked.symlink_to(os.path.relpath(old_entry, linked.parent))
            (old_assets / "models").write_text("#!/bin/sh\nprintf '%s\\n' old/model\n")
            (old_assets / "models").chmod(0o755)
            source = root / "source"
            assets = source / "install/completions"
            assets.mkdir(parents=True)
            for name in ("_splash", "splash.bash", "splash.fish"):
                (assets / name).write_text(f"fixture {name}\n")
            (assets / "models").write_text("#!/bin/sh\nprintf '%s\\n' new/model\n")
            (assets / "models").chmod(0o755)
            prefix.mkdir()
            formula = root / "splash.rb"
            formula.write_text(
                package.formula(
                    "test", "https://example.org/splash.tar.gz", "a" * 64, "26.4"
                )
            )
            # Match Homebrew's parent realpath and relative install_symlink
            # behavior while opt still points at the previously installed keg.
            driver = r"""
require "fileutils"
require "pathname"
class Pathname
  def install(files)
    mkpath
    FileUtils.cp_r(files, to_s)
  end
  def install_symlink(source)
    mkpath
    dstdir = realpath
    links = source.is_a?(Hash) ? source : {source => source.basename}
    links.each do |from, to|
      from = Pathname(from).expand_path(dstdir)
      from = from.dirname.realpath/from.basename if from.dirname.exist?
      FileUtils.ln_sf(from.relative_path_from(dstdir), dstdir/to)
    end
  end
end
module MacOS
  def self.full_version; "26.4"; end
end
class Requirement
  def self.fatal(*args); end
  def self.satisfy(*args, &block); end
end
class Formula
  [:desc, :homepage, :url, :version, :sha256, :license, :depends_on, :test].each do |name|
    define_singleton_method(name) { |*args, &block| }
  end
  attr_reader :libexec, :opt_libexec, :bin, :zsh_completion, :bash_completion, :fish_completion
  def initialize(prefix, opt)
    @libexec = prefix/"libexec"
    @opt_libexec = opt/"libexec"
    @bin = prefix/"bin"
    @bin.mkpath
    @zsh_completion = prefix/"share/zsh/site-functions"
    @bash_completion = prefix/"etc/bash_completion.d"
    @fish_completion = prefix/"share/fish/vendor_completions.d"
  end
  def chmod(mode, path); File.chmod(mode, path); end
  def odie(message); raise message; end
end
load ARGV[0]
Splash.new(Pathname(ARGV[1]), Pathname(ARGV[2])).install
"""
            subprocess.run(
                ["ruby", "-e", driver, str(formula), str(prefix), str(opt)],
                cwd=source,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(opt.resolve(), previous.resolve())
            for entry, asset in completion_entries:
                link = prefix / entry
                self.assertTrue(link.is_symlink())
                self.assertEqual(
                    link.resolve(strict=True),
                    (prefix / "libexec/install/completions" / asset).resolve(),
                )
                self.assertEqual(link.read_text(), f"fixture {asset}\n")
                linked = brew / entry
                linked.unlink()
                linked.symlink_to(os.path.relpath(link, linked.parent))
            opt.unlink()
            opt.symlink_to(prefix)
            shutil.rmtree(previous)
            for entry, asset in completion_entries:
                linked = brew / entry
                self.assertEqual(linked.read_text(), f"fixture {asset}\n")
                helper = linked.resolve(strict=True).parent / "models"
                result = subprocess.run(
                    [str(helper)], check=True, capture_output=True, text=True
                )
                self.assertEqual(result.stdout, "new/model\n")


class InstallerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.releases = self.root / "releases"
        self.bin = self.root / "bin"
        for folder in (self.root / "home", self.releases, self.bin):
            folder.mkdir()
        self.app = self.root / "home/Library/Application Support/Splash/app"
        self.command = self.bin / "splash"

    def publish(
        self,
        version,
        help_status=0,
        completions=("splash.bash", "_splash", "splash.fish"),
    ):
        name = f"splash-{version}-arm64-macos26"
        staging = self.root / "staging"
        release = staging / name
        (release / "python/bin").mkdir(parents=True)
        (release / "install").mkdir()
        (release / "release.json").write_text(f'{{"version": "{version}"}}\n')
        # The program the installer pipes in (-) runs in this Python, with
        # the flags it is given; any other run stands for launcher.py --help.
        interpreter = release / "python/bin/python3"
        interpreter.write_text(
            "#!/bin/sh\n"
            "for argument; do\n"
            f'    [ "$argument" = - ] && exec {shlex.quote(sys.executable)} "$@"\n'
            "done\n"
            f"exit {help_status}\n"
        )
        interpreter.chmod(0o755)
        (release / "install/launcher.py").write_text("# stub\n")
        (release / "engine").mkdir()
        (release / "engine/splash").write_text("# stub\n")
        if completions:
            assets = release / "install/completions"
            assets.mkdir()
            for asset in completions:
                (assets / asset).write_text(
                    f"SPLASH_COMPLETION_TEST_VERSION='{version}'\n"
                )
            helper = assets / "models"
            helper.write_text("#!/bin/sh\nprintf '%s\\n' fixture/model\n")
            helper.chmod(0o755)
        archive = self.releases / f"{name}.tar.gz"
        subprocess.run(
            ["tar", "-czf", str(archive), "-C", str(staging), name], check=True
        )
        shutil.rmtree(staging)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        (self.releases / f"{name}.tar.gz.sha256").write_text(
            f"{digest}  {name}.tar.gz\n"
        )
        (self.releases / "latest").write_text(f"{version}\n")

    def install(self, cwd=None):
        return subprocess.run(
            ["/bin/sh", str(package.ROOT / "dev/tools/install.sh")],
            cwd=cwd,
            env={
                "PATH": str(self.root / "commands") + os.pathsep + os.environ["PATH"],
                "HOME": str(self.root / "home"),
                "SPLASH_TOKEN": "test-token",
                "SPLASH_BIN_DIR": str(self.bin),
                "SPLASH_BASE_URL": self.releases.as_uri(),
            },
            capture_output=True,
            text=True,
        )

    def installed(self):
        return sorted(
            entry.name for entry in self.app.iterdir() if not entry.is_symlink()
        )

    def current(self):
        return Path(os.readlink(self.app / "current")).name

    def completion_version(self):
        script = self.app / "current/install/completions/splash.bash"
        result = subprocess.run(
            [
                "/bin/bash",
                "--noprofile",
                "--norc",
                "-c",
                'source "$1"; printf "%s" "$SPLASH_COMPLETION_TEST_VERSION"',
                "bash",
                str(script),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout

    def assertKeepsFirstVersion(self, result, command):
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(self.current(), "splash-1.0-arm64-macos26")
        self.assertEqual(self.command.read_text(), command)
        self.assertEqual(self.completion_version(), "1.0")

    def test_install_points_the_command_at_the_new_version_and_prunes_the_old(self):
        self.publish("1.0")
        first = self.install()
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(self.installed(), ["splash-1.0-arm64-macos26"])
        self.assertEqual(self.current(), "splash-1.0-arm64-macos26")
        self.assertIn("app/current/install/launcher.py", self.command.read_text())
        self.assertIn(
            'app/current/python/bin/python3" -s -u "', self.command.read_text()
        )
        self.assertTrue(os.access(self.command, os.X_OK))
        self.assertEqual(self.completion_version(), "1.0")
        self.assertIn(
            'source "$HOME/Library/Application Support/Splash/app/current/install/completions/splash.bash"',
            first.stdout,
        )
        self.assertIn(
            'source "$HOME/Library/Application Support/Splash/app/current/install/completions/splash.fish"',
            first.stdout,
        )
        self.assertIn("Zsh needs compinit initialized", first.stdout)
        self.publish("2.0")
        upgrade = self.install()
        self.assertEqual(upgrade.returncode, 0, upgrade.stderr)
        self.assertEqual(self.installed(), ["splash-2.0-arm64-macos26"])
        self.assertEqual(self.current(), "splash-2.0-arm64-macos26")
        self.assertEqual(self.completion_version(), "2.0")
        self.assertTrue(
            os.access(self.app / "current/install/completions/models", os.X_OK)
        )

    def test_live_serve_lock_blocks_upgrade_but_an_unlocked_file_does_not(self):
        self.publish("1.0")
        self.assertEqual(self.install().returncode, 0)
        command = self.command.read_text()
        self.publish("2.0")
        lock_path = self.app.parent / "runtime/serve.lock"
        with lock_path.open("a+") as lock:
            lock.write('{"pid":123,"model":"test/model","port":8000}')
            lock.flush()
            for mode in (fcntl.LOCK_EX, fcntl.LOCK_SH):
                with self.subTest(lock_mode=mode):
                    fcntl.flock(lock, mode | fcntl.LOCK_NB)
                    blocked = self.install()
                    self.assertKeepsFirstVersion(blocked, command)
                    self.assertIn("stop the running Splash server", blocked.stderr)
                    self.assertEqual(self.installed(), ["splash-1.0-arm64-macos26"])
                    fcntl.flock(lock, fcntl.LOCK_UN)
        self.assertEqual(self.install().returncode, 0)
        self.assertEqual(self.current(), "splash-2.0-arm64-macos26")

    def test_running_incomplete_same_version_is_not_replaced(self):
        self.publish("1.0")
        self.assertEqual(self.install().returncode, 0)
        release = self.app / "splash-1.0-arm64-macos26"
        (release / "release.json").unlink()
        marker = release / "in-use"
        marker.write_text("preserve")
        with (self.app.parent / "runtime/serve.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            blocked = self.install()
        self.assertEqual(blocked.returncode, 1, blocked.stderr)
        self.assertIn("stop the running Splash server", blocked.stderr)
        self.assertEqual(marker.read_text(), "preserve")
        self.assertFalse((release / "release.json").exists())
        self.assertEqual(self.current(), release.name)

    def test_upgrade_holds_the_lifecycle_lock_while_removing_the_old_version(self):
        self.publish("1.0")
        self.assertEqual(self.install().returncode, 0)
        self.publish("2.0")
        commands = self.root / "commands"
        commands.mkdir()
        proof = self.root / "lock-proof"
        old = self.app / "splash-1.0-arm64-macos26"
        lock = self.app.parent / "runtime/serve.lock"
        shim = commands / "rm"
        shim.write_text(
            f"#!{sys.executable}\n"
            "import fcntl, subprocess, sys\n"
            "from pathlib import Path\n"
            f"if {str(old)!r} in sys.argv:\n"
            f"    with open({str(lock)!r}, 'a+') as lock:\n"
            "        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
            "        except BlockingIOError:\n"
            f"            Path({str(proof)!r}).write_text('held')\n"
            "        else: sys.exit('upgrade released the lifecycle lock early')\n"
            "sys.exit(subprocess.call(['/bin/rm', *sys.argv[1:]]))\n"
        )
        shim.chmod(0o755)
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(proof.read_text(), "held")
        with lock.open("a+") as descriptor:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertFalse(old.exists())

    def test_the_lock_program_imports_nothing_from_the_working_directory(self):
        # Testers run the installer wherever their shell is. A pathlib.py
        # there, taken for the standard library's, would run with the token
        # and could end the program before it installs anything.
        self.publish("1.0")
        folder = self.root / "downloads"
        folder.mkdir()
        (folder / "pathlib.py").write_text("raise SystemExit(0)\n")
        result = self.install(cwd=folder)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.current(), "splash-1.0-arm64-macos26")

    def test_an_upgrade_cut_short_leaves_no_version_a_rerun_takes_for_downloaded(
        self,
    ):
        # The home folder on a volume of its own, as on an external drive: mv
        # into it from elsewhere copies, and here the volume fills as it
        # copies engine/, after release.json and what --help runs. However
        # the upgrade ends, a rerun installs 2.0 whole.
        self.publish("1.0")
        self.assertEqual(self.install().returncode, 0)
        self.publish("2.0")
        commands = self.root / "commands"
        commands.mkdir()
        shim = commands / "mv"
        shim.write_text(
            f"#!{sys.executable}\n"
            "import shutil, subprocess, sys\n"
            "from pathlib import Path\n"
            f"home = Path({str(self.root / 'home')!r})\n"
            "source, target = map(Path, sys.argv[-2:])\n"
            "if target.is_relative_to(home) and not source.is_relative_to(home):\n"
            "    shutil.copytree(source, target, ignore=shutil.ignore_patterns('engine'))\n"
            "    sys.exit('mv: No space left on device')\n"
            "sys.exit(subprocess.call(['/bin/mv', *sys.argv[1:]]))\n"
        )
        shim.chmod(0o755)
        self.install()
        rerun = self.install()
        self.assertEqual(rerun.returncode, 0, rerun.stderr)
        self.assertEqual(self.current(), "splash-2.0-arm64-macos26")
        self.assertTrue((self.app / "current/engine/splash").is_file())

    def test_older_release_without_completions_does_not_print_a_broken_source_command(
        self,
    ):
        self.publish("1.0", completions=())
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("source ", result.stdout)
        self.assertEqual(self.current(), "splash-1.0-arm64-macos26")

    def test_release_without_fish_completion_still_offers_bash_and_zsh(self):
        self.publish("1.0", completions=("splash.bash", "_splash"))
        result = self.install()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("completions/splash.bash", result.stdout)
        self.assertIn("completions/_splash", result.stdout)
        self.assertNotIn("splash.fish", result.stdout)

    def test_failed_same_version_check_preserves_absolute_and_relative_current(self):
        self.publish("1.0")
        first = self.install()
        self.assertEqual(first.returncode, 0, first.stderr)
        command = self.command.read_text()
        release = self.app / "splash-1.0-arm64-macos26"
        (release / "python/bin/python3").write_text("#!/bin/sh\nexit 1\n")
        current = self.app / "current"

        for target in (str(release), release.name):
            with self.subTest(target=target):
                current.unlink()
                current.symlink_to(target)
                failed = self.install()
                self.assertKeepsFirstVersion(failed, command)
                self.assertIn("fails 'splash --help'", failed.stderr)
                self.assertEqual(os.readlink(current), target)
                self.assertTrue(release.is_dir())
                self.assertEqual(current.resolve(strict=True), release.resolve())

    def test_failed_first_install_removes_the_unusable_version(self):
        self.publish("1.0", help_status=1)
        failed = self.install()
        self.assertEqual(failed.returncode, 1, failed.stderr)
        self.assertIn("fails 'splash --help'", failed.stderr)
        self.assertEqual(self.installed(), [])
        self.assertFalse((self.app / "current").exists())
        self.assertFalse(self.command.exists())

    def test_a_failed_install_keeps_the_installed_version_link_and_command(self):
        self.publish("1.0")
        first = self.install()
        self.assertEqual(first.returncode, 0, first.stderr)
        command = self.command.read_text()

        self.publish("2.0", help_status=1)
        smoke = self.install()
        self.assertKeepsFirstVersion(smoke, command)
        self.assertIn("fails 'splash --help'", smoke.stderr)
        self.assertEqual(self.installed(), ["splash-1.0-arm64-macos26"])

        self.publish("3.0")
        foreign = "#!/bin/sh\necho not the installer's\n"
        self.command.write_text(foreign)
        conflict = self.install()
        self.assertKeepsFirstVersion(conflict, foreign)
        self.assertIn("was not created by this installer", conflict.stderr)
        self.assertEqual(self.installed(), ["splash-1.0-arm64-macos26"])
        self.command.write_text(command)

        (self.bin / "splash.tmp").mkdir()
        blocked = self.install()
        self.assertKeepsFirstVersion(blocked, command)
        self.assertIn("could not write", blocked.stderr)
        self.assertEqual(
            self.installed(),
            ["splash-1.0-arm64-macos26", "splash-3.0-arm64-macos26"],
        )

    def test_printed_tester_instructions_install_from_the_published_repo(self):
        # The version just uploaded, also with --no-latest, while `latest`
        # names an earlier one.
        (self.root / "dist").symlink_to(self.releases)
        installer = self.root / "dev/tools/install.sh"
        installer.parent.mkdir(parents=True)
        shutil.copy(package.ROOT / "dev/tools/install.sh", installer)
        hub = self.root / "hub"
        hub.mkdir()

        def upload(path_or_fileobj, path_in_repo, repo_id):
            self.assertEqual(repo_id, "owner/splash-releases")
            data = path_or_fileobj
            if not isinstance(data, bytes):
                data = Path(data).read_bytes()
            (hub / path_in_repo).write_bytes(data)

        # This curl serves the uploaded files only to requests that carry the
        # token, as the private repo does.
        commands = self.root / "commands"
        commands.mkdir()
        curl = commands / "curl"
        curl.write_text(
            f"#!{sys.executable}\n"
            "import shutil, sys\n"
            "arguments = sys.argv[1:]\n"
            "config = arguments[arguments.index('--config') + 1]\n"
            "header = (sys.stdin if config == '-' else open(config)).read()\n"
            "if 'Authorization: Bearer test-token' not in header: sys.exit(22)\n"
            "prefix = 'https://huggingface.co/owner/splash-releases/resolve/main/'\n"
            "if not arguments[-1].startswith(prefix): sys.exit(22)\n"
            f"source = open({str(hub)!r} + '/' + arguments[-1][len(prefix):], 'rb')\n"
            "target = sys.stdout.buffer\n"
            "if '-o' in arguments:\n"
            "    target = open(arguments[arguments.index('-o') + 1], 'wb')\n"
            "shutil.copyfileobj(source, target)\n"
        )
        curl.chmod(0o755)
        for version, options in (("1.0", []), ("2.0", ["--no-latest"])):
            with self.subTest(version=version):
                self.publish(version)
                printed = io.StringIO()
                with (
                    mock.patch.object(publish_test, "ROOT", self.root),
                    mock.patch.object(publish_test, "HfApi") as api,
                    contextlib.redirect_stdout(printed),
                ):
                    api.return_value.upload_file.side_effect = upload
                    publish_test.main(
                        ["--version", version, "--macos-min", "26.4"]
                        + ["--repo", "owner/splash-releases", *options]
                    )
                result = subprocess.run(
                    ["/bin/sh", "-c", printed.getvalue().split("run:\n", 1)[1]],
                    env={
                        "PATH": str(commands) + os.pathsep + os.environ["PATH"],
                        "HOME": str(self.root / "home"),
                        "SPLASH_TOKEN": "test-token",
                        "SPLASH_BIN_DIR": str(self.bin),
                    },
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.current(), f"splash-{version}-arm64-macos26")
                self.assertIn(
                    "app/current/install/launcher.py", self.command.read_text()
                )
        self.assertEqual((hub / "latest").read_text(), "1.0\n")


if __name__ == "__main__":
    unittest.main()
