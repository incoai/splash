#!/usr/bin/env python3
"""Build the runtime-only macOS archive and its Homebrew formula."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_URL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/20260825/"
    "cpython-3.13.15%2B20260825-aarch64-apple-darwin-install_only_stripped.tar.gz"
)
PYTHON_SHA256 = "149038dd0c194c25d4616d7e42a35f67f2edee96412788f74115819b6a4c8548"
INSTALL_FILES = (
    "__init__.py",
    "launcher.py",
    "clients.py",
    "comfyui.py",
    "comfyui_models.py",
    "paths.py",
    "models.py",
    "components.py",
    "hub.py",
    "delta.py",
    "families.py",
    "generation_models.py",
    "assembly.py",
    "upstream.py",
    "diffusion.py",
    "local.py",
    "cached.py",
    "gguf.py",
    "requirements.txt",
    "generation-models.json",
    "suggested-models.tsv",
)
COMPLETION_FILES = (
    "models",
    "_splash",
    "splash.bash",
    "splash.fish",
)
SERVER_FILES = (
    "__init__.py",
    "server.py",
    "backend.py",
    "constraints.py",
    "output.py",
    "frontend.py",
    "chat_templates.py",
    "diagnostics.py",
    "chat_messages.py",
    "chat_format.py",
    "tool_schema.py",
    "tokenization.py",
    "json_codec.py",
    "lru.py",
    "latency.py",
    "metrics.py",
    "errors.py",
    "request_fields.py",
    "runtime.py",
    "protocol.py",
    "images.py",
    "documents.py",
    "document_worker.py",
    "videos.py",
    "video_worker.py",
    "http_security.py",
    "connections.py",
    "origins.py",
    "serve_options.py",
    "unix_socket.py",
    "thinking.py",
    "schema_validation.py",
    "crash_trace.py",
    "supervision.py",
    "serve_record.py",
    "loopback.py",
    "generate.py",
    "generation_jobs.py",
    "create.py",
    "multipart.py",
    "denoising.py",
    "references.py",
    "rewriting.py",
    "chat.html",
    "create.html",
    "favicon.svg",
)
# How each API dialect answers (server/dialects).
DIALECT_FILES = (
    "__init__.py",
    "anthropic.py",
    "generation.py",
    "openai.py",
    "responses.py",
    "scoring.py",
)
CHAT_ASSET_FILES = (
    "markdown-it-15.0.2.min.js",
    "highlight-11.12.0.min.js",
    "markdown-links.js",
    "github-11.12.0.min.css",
    "github-dark-11.12.0.min.css",
)
IDEOGRAM_PROMPT_FILES = ("text_to_image_v1.txt", "image_to_image_v1.txt")
# The nodes for ComfyUI, their page's script and their workflows.
PLUGIN = "comfyui/comfyui-splash"
PLUGIN_FILES = (
    "__init__.py",
    "between.py",
    "controls.py",
    "downloads.py",
    "engine.py",
    "families.py",
    "gguf.py",
    "later.py",
    "link.py",
    "model.py",
    "nodes.py",
    "patcher.py",
    "pixels.py",
    "places.py",
    "prompt.py",
    "stock.py",
    "text.py",
    "weights.py",
    "words.py",
)
WORKFLOW_FILES = (
    "Ideogram-4.6-Edit.json",
    "Ideogram-4.6.json",
    "MiniMax-H3-Image.json",
    "MiniMax-H3-Video-Fast.json",
    "MiniMax-H3-Video-from-First-and-Last-Frame.json",
    "MiniMax-H3-Video-from-Pictures.json",
    "MiniMax-H3-Video.json",
    "Qwen-Image-2.1-Turbo-Edit.json",
    "Qwen-Image-2.1-Turbo.json",
    "Z-Image-Turbo.json",
)
# What the list of templates shows of each.
CARD_FILES = tuple(name.replace(".json", ".jpg") for name in WORKFLOW_FILES)
# The languages of ComfyUI's page, which takes a plugin's words for its own language alone,
# and those that have the texts of the nodes.
LANGUAGES = (
    *("en", "zh", "zh-TW", "ja", "ko", "fr", "es", "it", "pt-BR", "ru", "tr", "ar"),
    *("fa", "he"),
)
TRANSLATED = ("zh", "zh-TW")
# The source folders the release ships, each with the files it ships of it.
SOURCE_FOLDERS = (
    ("install", INSTALL_FILES),
    ("install/completions", COMPLETION_FILES),
    ("server", SERVER_FILES),
    ("server/dialects", DIALECT_FILES),
    ("server/chat-assets", CHAT_ASSET_FILES),
    ("server/ideogram-prompts", IDEOGRAM_PROMPT_FILES),
    (PLUGIN, PLUGIN_FILES),
    (f"{PLUGIN}/example_workflows", (*WORKFLOW_FILES, *CARD_FILES)),
    (f"{PLUGIN}/web", ("downloads.js", "notice.js", "words.js", "workflows.js")),
    *(
        (
            f"{PLUGIN}/locales/{language}",
            ("main.json", *(("nodeDefs.json",) if language in TRANSLATED else ())),
        )
        for language in LANGUAGES
    ),
)
# Splash's license and the notices of the third-party code it ships.
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES")
# The GitHub repository releases are published from.
REPOSITORY = "incoai/splash"
# The engine's files in build/, and the host-step spin's library beside them
# when the build has one: a Metal compiler that refuses its kernel leaves none
# (Makefile, HOST_STEP_LIB), and the engine then runs awake host steps without
# the spin.
ENGINE_FILES = ("splash", "splash.metallib")
OPTIONAL_ENGINE_FILES = ("host-step.metallib",)
# Imports that exercise the staged runtime's native libraries, among them what
# Splash loads only once it is needed, and Splash's own entry modules, run from
# the runtime's directory. Pillow says that its color library does not load only
# as that is used.
SMOKE_IMPORTS = (
    "import sys; sys.path.insert(0, '.'); "
    "import tokenizers, llguidance, numpy, transformers, huggingface_hub, pypdfium2; "
    "import safetensors, PIL.ImageCms; PIL.ImageCms.createProfile('sRGB'); "
    "import server.server, install.launcher"
)


def archive_name(version, macos_min):
    """The release archive's name without its suffix. It names the major macOS
    the runtime is built for (26 for 26.4), as the formula and the cask do."""
    return f"splash-{version}-arm64-macos{macos_min.split('.')[0]}"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def python_distribution():
    """The pinned standalone Python, downloaded into build/release once and
    checked against PYTHON_SHA256."""
    cached = ROOT / "build/release/python-runtime.tar.gz"
    cached.parent.mkdir(parents=True, exist_ok=True)
    if not cached.exists() or digest(cached) != PYTHON_SHA256:
        with tempfile.NamedTemporaryFile(dir=cached.parent) as download:
            with urllib.request.urlopen(PYTHON_URL, timeout=60) as response:
                shutil.copyfileobj(response, download)
            download.flush()
            if digest(Path(download.name)) != PYTHON_SHA256:
                raise ValueError("Python distribution checksum mismatch")
            # Linked into place whole, so a concurrent build never reads part of it;
            # the download itself goes away with its temporary file.
            temporary = cached.with_name(f".{Path(download.name).name}")
            os.link(download.name, temporary)
            temporary.replace(cached)
    return cached


def stage_runtime(destination, version, checkout=None):
    """Copy the allowlisted files Splash ships into destination and write its
    release.json: version and, for the command line's archive, checkout, the
    commit and state of the checkout it is built from (main)."""
    for folder, names in (*SOURCE_FOLDERS, ("engine", ENGINE_FILES)):
        (destination / folder).mkdir(parents=True)
        source = ROOT / ("build" if folder == "engine" else folder)
        for name in names:
            shutil.copy2(source / name, destination / folder / name)
    for name in OPTIONAL_ENGINE_FILES:
        if (ROOT / "build" / name).exists():
            shutil.copy2(ROOT / "build" / name, destination / "engine" / name)
    for name in LICENSE_FILES:
        shutil.copy2(ROOT / name, destination / name)
    (destination / "release.json").write_text(
        json.dumps({"version": version, **(checkout or {})}, indent=2) + "\n"
    )


def build_runtime(destination, version, checkout=None):
    """Build the complete runtime in destination, an empty directory: the
    files stage_runtime copies, with checkout, and the standalone Python with
    install/requirements.txt, smoke-tested in place, and its bytecode. The
    release archive and Splash.app (package_app.py) ship this tree as it is:
    it holds no console script, and the runtime, which runs with
    PYTHONDONTWRITEBYTECODE=1, writes nothing into it."""
    distribution = python_distribution()
    stage_runtime(destination, version, checkout)
    with tarfile.open(distribution) as python:
        python.extractall(destination, filter="data")
    python = destination / "python/bin/python3"
    # Without the build Mac's user site-packages, which the standalone Python
    # reads: pip would take a pinned version it found there for installed and
    # leave it out of the stage.
    subprocess.run(
        [
            str(python),
            "-s",
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--no-compile",
            "-r",
            str(destination / "install/requirements.txt"),
        ],
        check=True,
    )
    # Exercise imports and the public entry point from the actual staged
    # runtime, not the developer's virtualenv or source PYTHONPATH, and, as
    # the runtime runs, without writing bytecode.
    subprocess.run(
        [str(python), "-I", "-B", "-c", SMOKE_IMPORTS], cwd=destination, check=True
    )
    # The server's entry point as the launcher starts it, which the import
    # above does not run, and the launcher as the commands start it. -s
    # keeps the build Mac's user site-packages from standing in for the
    # stage's pins, as PYTHONNOUSERSITE=1 and -s do when Splash runs them.
    # Not isolated: -I would ignore PYTHONPATH.
    subprocess.run(
        [str(python), "-B", "-s", "-P", "-m", "server.server", "--help"],
        cwd=destination,
        env={**os.environ, "PYTHONPATH": str(destination)},
        check=True,
        stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [str(python), "-B", "-s", str(destination / "install/launcher.py"), "--help"],
        cwd=destination,
        check=True,
    )
    # Only the interpreter stays in python/bin. The other entries are scripts
    # Splash never runs: the distribution's (pip, pydoc, ...) and the console
    # scripts pip installs (hf, tqdm, ...), whose shebangs name this stage.
    for entry in (destination / "python/bin").iterdir():
        if not re.fullmatch(r"python3(\.\d+)?", entry.name):
            entry.unlink()
    # The bytecode the distribution ships and pip's run writes goes, and all
    # of it is compiled anew: the runtime writes none, so without it every
    # process the app starts compiled what it imported (the 1.7.0 runtime on
    # the M5 Max Studio: `launcher.py --version` 170 ms, 47 ms with it; the
    # server's imports at each start 1.14 s, 0.53 s). The runtime is signed
    # and its sources never change, so a check of them at each import buys
    # nothing: the bytecode is checked by no time stamp or hash
    # (unchecked-hash), which an installer's copy, changing the times, would
    # otherwise make stale. It is named by its path in the runtime, its sets
    # in a fixed hash order, and -B keeps the compiler's own imports from
    # writing theirs first, stamped with times: each build writes the same
    # bytes. Transformers' 2,300 model modules stay source: 45 MB of
    # bytecode, of which the server's start imports three. The archive grows
    # from 80 to 103 MB. The plugin is for ComfyUI's Python, of any version.
    for cache in list(destination.rglob("__pycache__")):
        shutil.rmtree(cache)
    subprocess.run(
        [
            str(python),
            "-B",
            "-s",
            "-P",
            "-m",
            "compileall",
            "-q",
            "--invalidation-mode=unchecked-hash",
            f"-x/transformers/models/|/{PLUGIN}/",
            f"-s{destination}",
            str(destination),
        ],
        env={"PYTHONHASHSEED": "0"},
        check=True,
    )
    # That Python writes bytecode, which would break the runtime's signature. A file
    # where it would make the folder for it has it load the plugin without.
    (destination / PLUGIN / "__pycache__").touch()


def formula(version, url, checksum, macos_min):
    # Inputs are encoded as Ruby double-quoted literals with the backslash,
    # the quote and the interpolation opener escaped, so no path or URL can
    # become executable Ruby; double quotes are what `brew audit` expects.
    def quote(text):
        escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("#{", "\\#{")
        return '"' + escaped + '"'

    # The command runs the launcher as install.sh's does, with -s: the
    # bundled Python reads the user's site-packages ahead of its own
    # (launcher.serve).
    return f"""class SplashMacOSRequirement < Requirement
  fatal true
  satisfy(build_env: false) {{ OS.mac? && MacOS.full_version >= {quote(macos_min)} }}

  def message
    {quote(f"Splash requires macOS {macos_min} or newer.")}
  end
end

class Splash < Formula
  desc "Local inference engine for Apple silicon, built around the model"
  homepage "https://github.com/{REPOSITORY}"
  url {quote(url)}
  sha256 {quote(checksum)}
  license "Apache-2.0"

  depends_on arch: :arm64
  depends_on macos: :tahoe
  depends_on SplashMacOSRequirement

  def install
    libexec.install Dir["*"]
    (bin/"splash").write <<~SH
      #!/bin/sh
      export PYTHONDONTWRITEBYTECODE=1
      exec "#{{opt_libexec}}/python/bin/python3" -s -u "#{{opt_libexec}}/install/launcher.py" "$@"
    SH
    chmod 0755, bin/"splash"
    zsh_completion.install_symlink libexec/"install/completions/_splash"
    bash_completion.install_symlink libexec/"install/completions/splash.bash" => "splash"
    fish_completion.install_symlink libexec/"install/completions/splash.fish"
  end

  def caveats
    <<~CAVEAT
      Serve a model:
        splash serve --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M
    CAVEAT
  end

  test do
    assert_match version.to_s, shell_output("#{{bin}}/splash --version")
    assert_match "serve", shell_output("#{{bin}}/splash --help")
  end
end
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--macos-min", required=True, help="minimum macOS, e.g. 26.4")
    parser.add_argument(
        "--url", help="published tarball URL; defaults to GitHub Releases"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.version):
        parser.error("invalid release version")
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    name = archive_name(args.version, args.macos_min)
    archive = dist / f"{name}.tar.gz"
    if archive.exists():
        parser.error(f"release already exists: {archive}")

    def git(*arguments):
        return subprocess.run(
            ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()

    # The commit the archive is built from and whether its checkout was clean,
    # untracked files included, which the Makefile's wildcards build, whatever
    # status.showUntrackedFiles says: make release-app carries only an archive
    # built from a clean checkout of the commit it makes the app of
    # (release_app.command_line).
    checkout = {
        "commit": git("rev-parse", "HEAD"),
        "clean": not git("status", "--porcelain", "--untracked-files=normal"),
    }
    with tempfile.TemporaryDirectory(prefix=".package-", dir=dist) as temporary:
        stage = Path(temporary) / name
        stage.mkdir()
        build_runtime(stage, args.version, checkout)
        temporary_archive = Path(temporary) / archive.name
        with tarfile.open(temporary_archive, "w:gz") as release:
            release.add(stage, arcname=name)
        # An earlier release may still have a hard link to the checksum.
        # Replace both files by name so that its copies keep their bytes.
        checksum = digest(temporary_archive)
        sidecar = Path(temporary) / f"{archive.name}.sha256"
        sidecar.write_text(checksum + "\n")
        temporary_archive.replace(archive)
        sidecar.replace(dist / sidecar.name)
    url = (
        args.url
        or f"https://github.com/{REPOSITORY}/releases/download/{args.version}/{archive.name}"
    )
    (dist / "splash.rb").write_text(
        formula(args.version, url, checksum, args.macos_min)
    )
    print(
        f"Built {archive}; run make package-bottle RELEASE_VERSION={args.version} "
        "before publishing the Homebrew formula."
    )


if __name__ == "__main__":
    main()
