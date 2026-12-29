"""Track the configuration of each successful compiler/linker output."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path


def record_path(output):
    return Path(str(output) + ".config")


def matches(output, config):
    try:
        return record_path(output).read_text(encoding="ascii") == config + "\n"
    except (OSError, UnicodeError):
        return False


def run_configured(output, config, command):
    record = record_path(output)
    record.parent.mkdir(parents=True, exist_ok=True)
    # A failed compiler must not leave an old record that makes a retry look unnecessary.
    record.unlink(missing_ok=True)
    result = subprocess.run(command)
    if result.returncode:
        return result.returncode if result.returncode > 0 else 128 - result.returncode
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="ascii", dir=record.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(config + "\n")
        os.replace(temporary, record)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    # One Python start for every output: each make invocation runs this as it parses the Makefile.
    stale = modes.add_parser("stale")
    stale.add_argument("pairs", nargs="*", metavar="CONFIG=OUTPUT")
    record = modes.add_parser("record")
    record.add_argument("--config", required=True)
    record.add_argument("--output", required=True)
    record.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "stale":
        pairs = [pair.partition("=") for pair in args.pairs]
        print(
            " ".join(
                output for config, _, output in pairs if not matches(output, config)
            )
        )
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("record requires a compiler or linker command after --")
    return run_configured(args.output, args.config, command)


if __name__ == "__main__":
    raise SystemExit(main())
