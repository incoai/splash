#!/usr/bin/env python3
"""Compare the AIR of kernels in two Metal libraries.

Other symbols and types compare by their order of appearance, as the linker renumbers
them when unrelated code changes. Without --match the prefill kernels, the towers' and
the Neural Engine split's are left out. Exits 1 on any difference.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
import subprocess
import sys
from pathlib import Path

# The kernels only prefill or the towers run.
OTHER_PATHS = (
    "*prefill*",
    "vision_*",
    "dense_*",
    "norm_layer",
    "ane_ffn_*",
    "ane_mixer_*",
)
# A function's header in the disassembly: its module's offset, then its name.
HEADER = re.compile(r"^0x[0-9a-f]+ -- (.+):$", re.MULTILINE)
# A symbol a module defines: a function, or an internal or private variable.
DEFINITION = re.compile(
    r"^(?:define\b[^@\n]*@([-\w$.]+)\(|@([-\w$.]+) = (?:internal|private)\b)",
    re.MULTILINE,
)
SYMBOL = re.compile(r"@([-\w$.]+)")
# A module's type names, plain or quoted, and the class and function names in its alias metadata.
TYPE = r"(?:struct|class|union)\."
TYPE_NAMES = (
    (re.compile(rf'%(?:{TYPE}[-\w$.]+|"{TYPE}[^"]*")'), "%type.defined.{}"),
    (re.compile(r'!"_Z[^"]*"'), '!"_Z.defined.{}"'),
)


def library(path: Path) -> Path:
    """The metallib a path names: itself, or a build directory's or checkout's."""
    if path.is_file():
        return path
    for metallib in (path / "splash.metallib", path / "build/splash.metallib"):
        if metallib.is_file():
            return metallib
    raise FileNotFoundError(f"no splash.metallib in {path}")


def normalized(name: str, module: str) -> str:
    """`module` with its other symbols and type names, which unrelated code can
    change, renamed for the order in which each first appears."""
    defined = {
        function or variable for function, variable in DEFINITION.findall(module)
    } - {name}
    order: dict[str, int] = {}

    def rename(match: re.Match) -> str:
        symbol = match.group(1)
        if symbol not in defined:
            return match.group(0)
        return f"@defined.{order.setdefault(symbol, len(order))}"

    module = SYMBOL.sub(rename, module)
    for pattern, spelling in TYPE_NAMES:
        names: dict[str, int] = {}
        module = pattern.sub(
            lambda match: spelling.format(names.setdefault(match.group(0), len(names))),
            module,
        )
    return module


def functions(metallib: Path) -> dict[str, str]:
    """The SHA-256 of each function's disassembled AIR in a metallib."""
    listing = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal-objdump", "--metallib", "--disassemble"]
        + [str(metallib)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    # The file name and section title, then each function's name and module.
    parts = HEADER.split(listing)[1:]
    names, modules = parts[0::2], parts[1::2]
    if not names:
        raise RuntimeError(f"metal-objdump disassembled no function of {metallib}")
    if len(set(names)) != len(names):
        raise RuntimeError(f"{metallib} names a function twice")
    return {
        name: hashlib.sha256(normalized(name, module.strip()).encode()).hexdigest()
        for name, module in zip(names, modules)
    }


def matches(name: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def compare(baseline: dict[str, str], candidate: dict[str, str], chosen) -> dict:
    verdicts = {}
    for name in sorted(baseline.keys() | candidate.keys()):
        if not chosen(name):
            continue
        if name not in baseline:
            verdicts[name] = "only in candidate"
        elif name not in candidate:
            verdicts[name] = "only in baseline"
        else:
            verdicts[name] = (
                "identical" if baseline[name] == candidate[name] else "different"
            )
    return verdicts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ("baseline", "candidate"):
        parser.add_argument(
            name, type=Path, help="a metallib, or a build directory or checkout"
        )
    parser.add_argument(
        "--match",
        action="append",
        metavar="PATTERN",
        help="compare the functions whose name matches; repeatable "
        "(default: the kernels the decode path may run)",
    )
    args = parser.parse_args(argv)
    try:
        libraries = [library(args.baseline), library(args.candidate)]
    except FileNotFoundError as error:
        parser.error(str(error))
    try:
        baseline, candidate = (functions(metallib) for metallib in libraries)
    except subprocess.CalledProcessError as error:
        print(f"kernel identity: {error.stderr.strip()}", file=sys.stderr)
        return 2
    verdicts = compare(
        baseline,
        candidate,
        (lambda name: matches(name, args.match))
        if args.match
        else (lambda name: not matches(name, OTHER_PATHS)),
    )
    if not verdicts:
        parser.error("no function matches")
    for name, verdict in verdicts.items():
        print(f"{verdict}: {name}")
    differing = sum(verdict != "identical" for verdict in verdicts.values())
    print(
        f"kernel identity: {len(verdicts) - differing} of {len(verdicts)} "
        f"identical ({libraries[0]} against {libraries[1]})"
    )
    return 1 if differing else 0


if __name__ == "__main__":
    raise SystemExit(main())
