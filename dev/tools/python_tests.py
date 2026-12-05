#!/usr/bin/env python3
"""Run the Python tests a module to a process, several processes at a time.

Run as ``python dev/tools/python_tests.py --jobs N [--start DIR] [--pattern
GLOB]`` from the checkout's root, which make test-python does when
PYTHON_TEST_JOBS is above 1. It finds the modules unittest's discovery would
(``-s DIR -t . -p GLOB``: the files the pattern matches, in DIR and its
packages), runs each as ``python -m unittest MODULE``, the largest first, N at
a time, and prints a passing module's count and time on one line and a failing
module's whole output. It fails when a module does. The modules share nothing
but the checkout, as under discovery, where they run in one process one after
another.
"""

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatch
from pathlib import Path

# unittest's own test for a file discovery imports.
MODULE_FILE = re.compile(r"[_a-z]\w*\.py$", re.IGNORECASE)
RAN = re.compile(r"^Ran (\d+) tests? in ", re.MULTILINE)
OUTCOME = re.compile(r"^(?:OK|FAILED)(?: \((.*)\))?$", re.MULTILINE)


def modules(start: Path, pattern: str) -> list[Path]:
    """The files discovery imports as test modules: those the pattern
    matches in the start directory and in each package below it."""
    found = []
    for directory, subdirectories, files in os.walk(start):
        here = Path(directory)
        subdirectories[:] = sorted(
            each for each in subdirectories if (here / each / "__init__.py").is_file()
        )
        found += [
            here / name
            for name in sorted(files)
            if MODULE_FILE.match(name) and fnmatch(name, pattern)
        ]
    return found


def module_name(path: Path) -> str:
    return ".".join(path.with_suffix("").parts)


def counts(output: str) -> dict[str, int]:
    """The tests a module ran and its failures, errors and skips, from
    unittest's summary."""
    result = {"tests": sum(int(each) for each in RAN.findall(output))}
    for details in OUTCOME.findall(output):
        for item in filter(None, details.split(", ")):
            kind, _, number = item.partition("=")
            if number.isdigit():
                result[kind] = result.get(kind, 0) + int(number)
    return result


def run(name: str) -> tuple[str, int, str, float]:
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-m", "unittest", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return name, result.returncode, result.stdout, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, required=True)
    parser.add_argument("--start", type=Path, default=Path("dev/tests"))
    parser.add_argument("--pattern", default="test_*.py")
    arguments = parser.parse_args(argv)
    if arguments.jobs < 1:
        parser.error("--jobs takes a count of 1 or more")
    paths = modules(arguments.start, arguments.pattern)
    if not paths:
        print(f"no test modules match {arguments.pattern} in {arguments.start}")
        return 1
    # The largest first, so that none of the longest starts last.
    paths.sort(key=lambda path: path.stat().st_size, reverse=True)
    started = time.monotonic()
    totals: dict[str, int] = {}
    failed = []
    with ThreadPoolExecutor(arguments.jobs) as pool:
        for future in as_completed(
            [pool.submit(run, module_name(each)) for each in paths]
        ):
            name, returncode, output, seconds = future.result()
            found = counts(output)
            for kind, number in found.items():
                totals[kind] = totals.get(kind, 0) + number
            if returncode:
                failed.append(name)
                print(f"FAIL {name} ({seconds:.1f} s):\n{output}", flush=True)
            else:
                print(
                    f"ok   {name}: {found['tests']} tests in {seconds:.1f} s",
                    flush=True,
                )
    details = ", ".join(
        f"{kind}={number}" for kind, number in sorted(totals.items()) if kind != "tests"
    )
    print(
        f"Ran {totals.get('tests', 0)} tests in {len(paths)} modules, {arguments.jobs} at a time, "
        f"in {time.monotonic() - started:.1f} s" + (f" ({details})" if details else "")
    )
    if failed:
        print("failed: " + " ".join(sorted(failed)))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
