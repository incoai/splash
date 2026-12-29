#!/usr/bin/env python3
"""Enforce production dependency boundaries, the engine's size, no references to notes
outside the repository, and no Hugging Face tokens in CI."""

from __future__ import annotations

import ast
import io
import posixpath
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".m", ".mm", ".metal"}
INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*(["<])([^">]+)[">]', re.MULTILINE)
# Tile, split and kernel-configuration names runtime/ops owns: model/ and
# engine/ size workspaces through the operators, never through these.
OPERATOR_WORKSPACE_POLICY_NAMES: tuple[str, ...] = (
    "attentionTiles",
    "kAttentionTileRows",
    "kAttentionMaximumSplits",
    "kAttentionSequenceSplits",
    "moeMaximumTiles",
    "LinearTile",
    "LinearConfig",
    "MoeExpertTile",
    "MoeConfig",
)
OPERATOR_WORKSPACE_POLICY = re.compile(
    r"\b(?:" + "|".join(OPERATOR_WORKSPACE_POLICY_NAMES) + r")\b"
)
# They count sleep on macOS: AwakeClock measures durations, system_clock instants.
SLEEP_COUNTING_CLOCK = re.compile(
    r"\b(?:steady_clock|high_resolution_clock|wait_for|try_lock_for"
    r"|try_acquire_for)\b"
)
# Metal makes all of an attached set resident; a command names what it uses.
ATTACHED_RESIDENCY_SET = re.compile(r"\b(?:addResidencySets?|useResidencySets?)\b")
# Page storage alone writes addresses, as it names the memory a table reaches.
GPU_ADDRESS = re.compile(r"\bgpuAddress\s*\(\s*\)")
GPU_ADDRESS_WRITERS = frozenset({"runtime/ops/PageStorage.cpp"})
# The variables huggingface_hub reads a token from, and the repository
# secrets a workflow would pass one in.
HUGGING_FACE_TOKEN = re.compile(
    r"\b(?:HF_TOKEN|HUGGING_FACE_HUB_TOKEN)\b|\bsecrets\s*(?:\.\s*|\[\s*['\"])HF_"
)
# Engine files that build concrete models or parse their options.
ENGINE_ASSEMBLY = (
    "runtime/engine/Bootstrap.hpp",
    "runtime/engine/Bootstrap.mm",
    "runtime/engine/RuntimeResources.hpp",
    "runtime/engine/RuntimeResources.mm",
    "runtime/engine/StreamedMemoryPlan.hpp",
    "runtime/engine/StreamedMemoryPlan.cpp",
    "runtime/engine/NativeArguments.hpp",
    "runtime/engine/NativeArguments.cpp",
)
# The model headers engine policy may include: the boundary, the types it
# exposes, and the storage the KV tier uses.
ENGINE_MODEL_BOUNDARY = frozenset(
    {
        "model/Model.hpp",
        "model/CommandCost.hpp",
        "model/ElasticPool.hpp",
        "model/LatencyHistogram.hpp",
        "model/SlotFile.hpp",
        "model/SsdReaders.hpp",
        "model/KvCopyRead.hpp",
        "model/StateTransfer.hpp",
        "model/WeightMemory.hpp",
    }
)
# Top down: each layer's sources (a directory, a file, or "/*", the files directly in
# one) and the layers they may include. The most specific member holds a source.
LAYERS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("frontend", ("server/", "splash", "install/", "app/"), ()),
    ("startup", ("runtime/main.mm",), ("engine assembly", "engine", "shared")),
    (
        "engine assembly",
        ENGINE_ASSEMBLY,
        ("engine", "model interface", "model", "ops", "metal", "kernels", "shared"),
    ),
    ("engine", ("runtime/engine/",), ("model interface", "shared")),
    (
        "model interface",
        tuple(sorted(f"runtime/{header}" for header in ENGINE_MODEL_BOUNDARY)),
        ("ops", "metal", "kernels", "shared"),
    ),
    (
        "model",
        ("runtime/model/",),
        ("model interface", "ops", "metal", "kernels", "shared"),
    ),
    ("ops", ("runtime/ops/",), ("ane", "cpu", "metal", "kernels", "shared")),
    ("cpu", ("runtime/cpu/",), ("kernels",)),
    ("ane", ("runtime/ane/",), ("metal", "shared")),
    ("metal", ("runtime/metal/",), ("kernels", "shared")),
    ("kernels", ("runtime/metal/kernels/", "runtime/metal/abi/"), ()),
    ("shared", ("runtime/*",), ()),
)
# (source, include) pairs that cross a layer; one that no longer does is an error.
LAYER_EXCEPTIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # Types the model interface exposes from below it.
        ("runtime/engine/Engine.hpp", "ops/Vision.hpp"),
        ("runtime/engine/KvCache.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/KvPool.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryLedger.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "ops/PagedKv.hpp"),
        ("runtime/engine/MemoryControl.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/MemoryGovernor.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/NativeRuntime.cpp", "metal/MetalBackend.hpp"),
        ("runtime/metal/MetalBackend.mm", "cpu/Doze.hpp"),
        ("runtime/engine/MemoryTurns.hpp", "metal/Allocation.hpp"),
        ("runtime/engine/AneFfnStartup.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/SplitLoan.hpp", "model/ModelFactory.hpp"),
        ("runtime/engine/SplitLoan.hpp", "model/RuntimeArenas.hpp"),
        ("runtime/engine/SplitLoan.hpp", "ops/AneFfn.hpp"),
        ("runtime/engine/WeightResidency.hpp", "metal/Allocation.hpp"),
        # Operator and device facts the engine reads past the interface.
        ("runtime/engine/AneFfnStartup.cpp", "ane/Program.hpp"),
        ("runtime/engine/AneFfnStartup.hpp", "ops/AneFfn.hpp"),
        ("runtime/engine/AneFfnStartup.hpp", "ops/AneFfnCalibration.hpp"),
        ("runtime/engine/KvPageTier.hpp", "ops/KvSlotFormat.hpp"),
        ("runtime/engine/KvPageTier.hpp", "ops/PageStorage.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "metal/DeviceCapabilities.hpp"),
        ("runtime/engine/MemoryPlan.hpp", "ops/GDN.hpp"),
        # The status writer renders model, device and assembly telemetry.
        ("runtime/engine/Status.cpp", "engine/RuntimeResources.hpp"),
        ("runtime/engine/Status.hpp", "metal/MetalBackend.hpp"),
        ("runtime/engine/Status.hpp", "model/ExpertStoreStats.hpp"),
        ("runtime/engine/Status.hpp", "model/KvReadStats.hpp"),
        ("runtime/engine/Status.hpp", "model/SparseRowStore.hpp"),
        # Startup reads the model's descriptor past engine assembly.
        ("runtime/main.mm", "model/ModelDescriptor.hpp"),
    }
)
# A runtime source a frontend file names outside its comments, as a path to
# read or build from.
RUNTIME_PATH = re.compile(r"(?<![\w.-])runtime/[\w./-]*\w")
# Amendments, drafts, logs, reports and rulings stamped with a time.
OUTSIDE_NOTE = re.compile(
    r"\bamend/|\bDESIGN(?:-\w|[ ]§|[ ]section\b)|\bAMENDMENTS\b|\bATTEMPTS\b"
    r"|(?i:\bmerge[ ]report)"
    r"|\b(?i:owner|coordinator)(?:'s)?(?:[^\W\d_]|[ ]){1,12}?\(?"
    r"(?:\d{1,2}-\d{2}[ ])?\d{1,2}:\d{2}\b"
)
# A path in prose (comments, docstrings, docs) whose first directory is the
# repository's, at its root or an include root: it names a file that exists.
PROSE_PATH = re.compile(
    r"(?<![\w./~:@$-])((?:\.\.?/)*(?:[A-Za-z_][\w.-]*/)+[\w.-]*\w\."
    r"(?:md|py|hpp|h|cpp|cc|c|mm|m|metal|swift|json|jsonl|txt|sh|mk|yml|toml"
    r"|js|css|html|jinja|tsv))(?![\w/])"
)
# runtime/engine's production lines, which go down unless the owner raises
# them; why each raise was made is in the git log of this line.
ENGINE_LINE_BUDGET = 31_312
C_LIKE_SUFFIXES = SOURCE_SUFFIXES | {".swift"}
HASH_COMMENT_SUFFIXES = {"", ".sh", ".bash", ".fish", ".mk", ".yml", ".yaml", ".toml"}
C_LIKE_COMMENT = re.compile(
    r"\"(?:\\.|[^\"\\\n])*\"|(?<!\w)'(?:\\.|[^'\\\n])*'|(//[^\n]*|/\*.*?\*/)", re.S
)
HASH_COMMENT = re.compile(r"(?:^|(?<=\s))#[^\n]*", re.M)


def production_sources() -> list[Path]:
    return sorted(
        path
        for path in (ROOT / "runtime").rglob("*")
        if path.is_file() and path.suffix in SOURCE_SUFFIXES
    )


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def include_paths(path: Path, text: str) -> list[str]:
    """Each include as the path below runtime/ the compiler reads: a quoted one beside
    the including file if there, else on -Iruntime."""
    result = []
    for delimiter, include in INCLUDE.findall(text):
        beside = posixpath.normpath((path.parent / include).as_posix())
        if delimiter == '"' and Path(beside).is_file():
            include = posixpath.relpath(beside, (ROOT / "runtime").as_posix())
        result.append(posixpath.normpath(include))
    return result


def holds(member: str, path: str) -> bool:
    """Whether a layer's member holds a path; "/*" only a file that exists, as <cstdint>
    would look like one."""
    if member.endswith("/*"):
        return posixpath.dirname(path) == member[:-2] and (ROOT / path).is_file()
    return path in (member, member.rstrip("/")) or (
        member.endswith("/") and path.startswith(member)
    )


def layer_of(path: str) -> str | None:
    """The layer of the most specific, longest, member that holds a path."""
    return max(
        (
            (len(member), layer)
            for layer, members, _ in LAYERS
            for member in members
            if holds(member, path)
        ),
        default=(0, None),
    )[1]


def crossing(name: str, dependency: str) -> str | None:
    """The layer a source's dependency, as a repository path, is on when the
    source's own layer may not depend on it."""
    layer, target = layer_of(name), layer_of(dependency)
    edges = next((edges for each, _, edges in LAYERS if each == layer), ())
    if target is None or target in (layer, *edges):
        return None
    return target


def check_layers(name: str, dependencies: list[str]) -> list[str]:
    """A source's dependencies, as repository paths, on layers its own may not
    depend on, besides the exceptions; a source in no layer is one error."""
    layer = layer_of(name)
    if layer is None:
        return [f"{name}: belongs to no layer"]
    return [
        f"{name}: {layer} depends on {target} ({dependency.removeprefix('runtime/')})"
        for dependency in dependencies
        if (target := crossing(name, dependency)) is not None
        and (name, dependency.removeprefix("runtime/")) not in LAYER_EXCEPTIONS
    ]


def stale_layer_exceptions() -> list[tuple[str, str]]:
    """The layer exceptions whose source no longer includes the header, or
    whose include no longer crosses a layer."""
    return sorted(
        (source, include)
        for source, include in LAYER_EXCEPTIONS
        if not (ROOT / source).is_file()
        or include not in include_paths(ROOT / source, (ROOT / source).read_text())
        or crossing(source, f"runtime/{include}") is None
    )


def split_prose(name: str, text: str) -> tuple[str, str]:
    """A file's code, and its prose: comments, Python docstrings, and the
    whole of a Markdown document. Data files have no prose."""
    suffix = Path(name).suffix
    if suffix == ".md":
        return "", text
    if suffix == ".py":
        code, prose = [], []
        statement_start = True
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT or (
                token.type == tokenize.STRING and statement_start
            ):
                prose.append(token.string)
            else:
                code.append(token.string)
            if token.type not in (tokenize.NL, tokenize.COMMENT):
                statement_start = token.type in (
                    tokenize.NEWLINE,
                    tokenize.INDENT,
                    tokenize.DEDENT,
                )
        return "\n".join(code), "\n".join(prose)
    if suffix in C_LIKE_SUFFIXES:
        comments = [match for match in C_LIKE_COMMENT.finditer(text) if match[1]]
    elif suffix in HASH_COMMENT_SUFFIXES:
        comments = list(HASH_COMMENT.finditer(text))
    else:
        return text, ""
    code, start = [], 0
    for comment in comments:
        code.append(text[start : comment.start()])
        start = comment.end()
    code.append(text[start:])
    return " ".join(code), "\n".join(comment.group() for comment in comments)


def repository_files() -> list[str]:
    """The checkout's files that git does not ignore, which leaves out builds,
    downloaded models and tokens."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode()
    return sorted(name for name in listing.split("\0") if (ROOT / name).is_file())


def note_references(
    name: str, text: str, files: set[str], directories: set[str]
) -> list[str]:
    """A file's references to notes outside the repository: their names
    anywhere, and paths in its prose that name no repository file."""
    found = [
        f"refers to a note outside the repository ({match.group()})"
        for match in OUTSIDE_NOTE.finditer(text)
    ]
    _, prose = split_prose(name, text)
    # The checkout's root and the include roots (-Iruntime, -Idev).
    bases = ("", "runtime/", "dev/")
    here = posixpath.dirname(name)
    for match in PROSE_PATH.finditer(prose):
        path = match[1]
        if OUTSIDE_NOTE.search(path):
            continue
        candidates = [posixpath.normpath(posixpath.join(here, path))]
        if not path.startswith("."):
            # A document is the repository's wherever it is named; another
            # file is when its first directory is.
            if not path.endswith(".md") and not any(
                base + path.split("/")[0] in directories for base in bases
            ):
                continue
            candidates += [posixpath.normpath(base + path) for base in bases]
        if not any(each in files or each in directories for each in candidates):
            found.append(f"names a missing repository file ({path})")
    return found


def check_note_references() -> list[str]:
    """References to notes outside the repository and missing repository
    paths in repository files."""
    files = repository_files()
    known = set(files)
    directories = {
        parent.as_posix()
        for name in files
        for parent in Path(name).parents
        if parent != Path(".")
    }
    errors = []
    for name in files:
        try:
            text = (ROOT / name).read_text()
        except UnicodeDecodeError:
            continue
        found = note_references(name, text, known, directories)
        errors += [f"{name}: {reference}" for reference in found]
    return errors


def engine_lines() -> int:
    """runtime/engine's production lines."""
    return sum(
        len(path.read_text(errors="replace").splitlines())
        for path in production_sources()
        if relative(path).startswith("runtime/engine/")
    )


def check_engine_size(lines: int) -> list[str]:
    """runtime/engine's lines over its budget."""
    if lines <= ENGINE_LINE_BUDGET:
        return []
    return [
        f"runtime/engine holds {lines} production lines, over its budget "
        f"{ENGINE_LINE_BUDGET}"
    ]


def imported_module(call: ast.Call) -> str | None:
    """The module an importlib.import_module or __import__ call names."""
    name = getattr(call.func, "attr", getattr(call.func, "id", None))
    if name in ("import_module", "__import__") and call.args:
        argument = call.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
    return None


def absolute_module(name: str, package: str) -> str:
    """The full name of a module that a module of package names, relatively
    or not."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    base = package.rsplit(".", level - 1)[0]
    return f"{base}.{name[level:]}" if name[level:] else base


def imported_modules(tree: ast.AST, package: str) -> set[str]:
    """The full names of the modules a module of package imports. A name
    imported from a module may be a submodule of it, so it counts as one."""
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = absolute_module("." * node.level + (node.module or ""), package)
            modules.add(base)
            modules.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Call) and (module := imported_module(node)):
            modules.add(absolute_module(module, package))
    return modules


def check_server_dependencies() -> list[str]:
    # Dialects import neither the engine nor one another; request bridges, no HTTP.
    upper = {"frontend", "chat_messages", "dialects"}
    forbidden = {
        "backend": upper,
        "constraints": {*upper, "backend", "output"},
        "output": {*upper, "backend", "constraints"},
        "runtime": {*upper, "backend", "constraints", "output"},
        "frontend": {"dialects"},
        "chat_messages": {"frontend", "dialects"},
        "dialects": {"frontend", "backend", "runtime"},
    }
    errors = []
    for path in sorted((ROOT / "server").rglob("*.py")):
        # A module of a subpackage is held to its subpackage's rule.
        layer = path.relative_to(ROOT / "server").with_suffix("").parts[0]
        if layer == "server":
            continue
        blocked = {"server", *forbidden.get(layer, ())}
        package = ".".join(path.relative_to(ROOT).parent.parts)
        modules = imported_modules(ast.parse(path.read_text()), package)
        if layer == "dialects" and path.name != "__init__.py":
            dialects = {
                module.split(".")[2]
                for module in modules
                if module.startswith("server.dialects.")
            }
            errors.extend(
                f"{relative(path)}: imports sibling dialect {name}"
                for name in sorted(dialects)
            )
        # With server/ on the path a bare name imports a server module too.
        dependencies = {
            module.removeprefix("server.").split(".")[0]
            for module in modules
            if module != "server"
        }
        for dependency in sorted(dependencies & blocked):
            errors.append(f"{relative(path)}: imports upper serving layer {dependency}")
    return errors


def check_package_imports() -> list[str]:
    # Relative, one way; only the installer's entry points name their package (PEP 366).
    header = ast.dump(
        ast.parse('__name__ == "__main__" and not __package__', mode="eval").body
    )
    entry_points = {
        "install/launcher.py",
        "install/models.py",
        "install/local.py",
        "install/cached.py",
        "install/families.py",
    }
    errors = []
    for package in ("server", "install"):
        # A package's subpackages are its own modules too.
        paths = sorted((ROOT / package).rglob("*.py"))
        own_names = {
            package,
            *(
                path.relative_to(ROOT / package).with_suffix("").parts[0]
                for path in paths
            ),
        }
        for path in paths:
            name = relative(path)
            tree = ast.parse(path.read_text())
            allowed = set()
            if name in entry_points:
                allowed = {
                    id(node)
                    for statement in tree.body
                    if isinstance(statement, ast.If)
                    and ast.dump(statement.test) == header
                    for node in ast.walk(statement)
                }
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and not node.level:
                    modules = [node.module]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    modules = []
                for module in modules:
                    if module.split(".")[0] in own_names:
                        errors.append(
                            f"{name}: imports {module} without a relative import"
                        )
                if (
                    isinstance(node, ast.Name)
                    and node.id == "__package__"
                    and id(node) not in allowed
                ):
                    errors.append(f"{name}: reads __package__")
    return errors


def check_workflows() -> list[str]:
    # CI installs public models alone, which need no token, and a token a
    # workflow passes reaches every program its job runs.
    return [
        f"{relative(path)}: passes a Hugging Face token ({match.group()})"
        for path in sorted((ROOT / ".github/workflows").glob("*.y*ml"))
        if (match := HUGGING_FACE_TOKEN.search(path.read_text()))
    ]


def check_frontend() -> list[str]:
    """The includes and named paths into the runtime of the frontend's files
    git does not ignore."""
    errors = []
    for name in repository_files():
        if layer_of(name) != "frontend":
            continue
        path = ROOT / name
        text = path.read_text(errors="replace")
        if path.suffix in SOURCE_SUFFIXES:
            dependencies = [
                f"runtime/{include}" for include in include_paths(path, text)
            ]
        else:
            code, _ = split_prose(name, text)
            dependencies = [match.group() for match in RUNTIME_PATH.finditer(code)]
        errors += check_layers(
            name, [posixpath.normpath(each) for each in dependencies]
        )
    return errors


def check() -> list[str]:
    errors = check_server_dependencies() + check_package_imports() + check_workflows()
    client_names = re.compile(r"\b(?:Claude Code|OpenCode|Codex|Hermes)\b", re.I)

    for path in production_sources():
        name = relative(path)
        text = path.read_text(errors="replace")
        includes = include_paths(path, text)
        for include in includes:
            if include.startswith("tests/"):
                errors.append(f"{name}: production depends on test code {include}")
        errors += check_layers(name, [f"runtime/{include}" for include in includes])
        if name.startswith("runtime/model/"):
            if re.search(r"\b(?:graph|commandGraph)\.add\s*\(", text):
                errors.append(f"{name}: model dispatches a Metal pipeline directly")
        if name.startswith(("runtime/model/", "runtime/engine/")):
            if OPERATOR_WORKSPACE_POLICY.search(text):
                layer = name.split("/")[1]
                errors.append(f"{name}: {layer} owns an operator workspace policy")
        if name.startswith("runtime/engine/") and re.search(
            r"^namespace splash\s*\{", text, re.MULTILINE
        ):
            errors.append(f"{name}: engine declarations leak into root namespace")
        if client_names.search(text):
            errors.append(
                f"{name}: production backend contains client-specific behavior"
            )
        # Every timeout and duration counts time the Mac is awake, as the
        # server's time.monotonic() does.
        if SLEEP_COUNTING_CLOCK.search(text):
            errors.append(f"{name}: measures time on a clock that counts sleep")
        if ATTACHED_RESIDENCY_SET.search(text):
            errors.append(
                f"{name}: attaches a residency set to a queue or command buffer"
            )
        if (
            not name.startswith("runtime/metal/")
            and name not in GPU_ADDRESS_WRITERS
            and GPU_ADDRESS.search(text)
        ):
            errors.append(f"{name}: writes a GPU address outside page storage")
    return errors


def stale_policy_names() -> list[str]:
    """The guarded operator policy names no source under runtime/ops uses,
    which the rule would keep guarding for nothing."""
    operators = [
        path.read_text(errors="replace")
        for path in production_sources()
        if relative(path).startswith("runtime/ops/")
    ]
    return [
        name
        for name in OPERATOR_WORKSPACE_POLICY_NAMES
        if not any(re.search(rf"\b{name}\b", text) for text in operators)
    ]


def missing_listed_paths() -> list[str]:
    """The layers' members that are not in the repository."""
    listed = {
        member.removesuffix("/*").rstrip("/")
        for _, members, _ in LAYERS
        for member in members
    }
    return sorted(path for path in listed if not (ROOT / path).exists())


def main() -> int:
    errors = check() + check_frontend() + check_note_references()
    errors += [
        f"rule guards vanished operator policy symbol {name}"
        for name in stale_policy_names()
    ]
    errors += [
        f"layer exception {source} -> {include} no longer crosses a layer: remove it"
        for source, include in stale_layer_exceptions()
    ]
    errors += [
        f"rule names {path}, which is not in the repository: remove it"
        for path in missing_listed_paths()
    ]
    lines = engine_lines()
    print(f"runtime/engine: {lines} production lines, budget {ENGINE_LINE_BUDGET}")
    errors += check_engine_size(lines)
    if errors:
        for error in errors:
            print(f"architecture error: {error}", file=sys.stderr)
        return 1
    print("backend architecture: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
