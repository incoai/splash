import io
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from install import families, launcher, models
from server import serve_options

ROOT = Path(__file__).resolve().parents[3]

# The options of `splash serve` the models of each family cannot use, as the
# engine's facts of its layout and the family's release give them.
UNUSABLE = {
    "Qwen3.8-27B": {
        "--expert-memory",
        "--expert-file-cache",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--loop-adapter",
    },
    "Qwen3.6-35B-A3B": {
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--loop-adapter",
    },
    "Qwen3.5-122B-A10B": {
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--loop-adapter",
    },
    "Qwen3.8-Flash-Next": {"--disable-ane", "--recalibrate-ane", "--loop-adapter"},
    "Qwen4-35B-A3B": {"--disable-ane", "--recalibrate-ane"},
    "Flint": {
        "--language-only",
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--max-image-pixels",
        "--reasoning-effort",
        "--default-reasoning-effort",
        "--strict-thinking",
        "--loop-adapter",
    },
    # Its effort reaches its template, which tells the model, but the model
    # opens its reasoning itself, which a thinking budget caps from its
    # opening tokens; it has no recurrent state.
    "Inkling-2-Mini": {
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--strict-thinking",
        "--loop-adapter",
    },
    "Nemotron-Cascade-3-30B-A3B": {
        "--language-only",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--max-image-pixels",
        "--loop-adapter",
    },
    "Nemotron-3.5-Lightning-30B-A3B": {
        "--language-only",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--disable-ane",
        "--recalibrate-ane",
        "--max-image-pixels",
        "--loop-adapter",
    },
    # Its effort reaches its template, which tells the model, but the model
    # opens its reasoning itself, in a message to itself, which a thinking
    # budget caps from its header; it has no recurrent state.
    "Muse-Glimmer-1.5-30B": {
        "--expert-memory",
        "--expert-file-cache",
        "--state-format",
        "--cached-states",
        "--ple-memory",
        "--ple-file-cache",
        "--sparse-kv-memory",
        "--strict-thinking",
        "--loop-adapter",
    },
}
# The MTP head's option acts on the Nemotron-H families alone (mtp_drafter).
for name, flags in UNUSABLE.items():
    if not name.startswith("Nemotron"):
        flags.add("--mtp-depth")
# The context each family's models serve: their native window, and the most
# past it, with YaRN, which stretches only the Qwen families'. Inkling 2's own
# window, 1048576 tokens, is served up to the 1010000 it was validated at;
# Qwen4-35B-A3B's and Muse Glimmer's native windows are the runtime's KV
# ceiling, without YaRN.
CONTEXT = {
    "Flint": (262144, 262144),
    "Inkling-2-Mini": (1010000, 1010000),
    "Qwen4-35B-A3B": (1048576, 1048576),
    "Muse-Glimmer-1.5-30B": (1048576, 1048576),
    "Nemotron-Cascade-3-30B-A3B": (1048576, 1048576),
    "Nemotron-3.5-Lightning-30B-A3B": (262144, 262144),
}


class OptionReportTests(unittest.TestCase):
    def test_each_family_is_offered_the_options_its_models_can_use(self):
        # The engine's own facts (its families command), as the app reads
        # them through the script.
        engine_facts = json.loads(models.run_engine(["families"], "family report"))
        report = families.option_report(engine_facts)
        self.assertEqual(
            {name: set(family["unusable"]) for name, family in report.items()},
            UNUSABLE,
        )
        self.assertEqual(
            {
                name: (family["context_tokens"], family["max_context_tokens"])
                for name, family in report.items()
            },
            {name: CONTEXT.get(name, (262144, 1010000)) for name in UNUSABLE},
        )
        # The drafts each family named before its own, which the app offers
        # an installation of the update from.
        self.assertEqual(
            {name: family["former_drafts"] for name, family in report.items()},
            {
                name: ["RadixArk/Qwen4-35B-A3B-Dflash2"]
                if name == "Qwen4-35B-A3B"
                else []
                for name in UNUSABLE
            },
        )
        # Each family's default --activations, which the app's menu names.
        self.assertEqual(
            {name: family["activations"] for name, family in report.items()},
            {
                name: "bf16"
                if name in {"Inkling-2-Mini", "Qwen4-35B-A3B", "Muse-Glimmer-1.5-30B"}
                else "auto"
                for name in UNUSABLE
            },
        )
        # The app offers each 4-bit KV format only to its own family.
        formats = {name: ["int8", "bf16"] for name in UNUSABLE}
        formats["Qwen4-35B-A3B"].append("nvfp4")
        formats["Muse-Glimmer-1.5-30B"].append("q4_gs32_zpf16")
        self.assertEqual(
            {name: family["kv_formats"] for name, family in report.items()},
            formats,
        )
        # The sampling a request gets unless it names its own, which the
        # app's sampling fields show.
        self.assertEqual(
            report["Inkling-2-Mini"]["sampling"],
            {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
        )
        self.assertEqual(
            report["Qwen3.6-35B-A3B"]["sampling"],
            {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        )
        self.assertEqual(
            report["Qwen3.5-122B-A10B"]["sampling"],
            {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        )
        for nemotron in ("Nemotron-Cascade-3-30B-A3B", "Nemotron-3.5-Lightning-30B-A3B"):
            self.assertEqual(
                report[nemotron]["sampling"],
                {"temperature": 1.0, "top_p": 0.95, "top_k": 0},
            )
        # --max-context takes at most the most context any family serves.
        self.assertEqual(
            serve_options.MAX_CONTEXT_TOKENS,
            max(facts["max_context_tokens"] for facts in engine_facts.values()),
        )

    def test_every_option_that_needs_a_fact_is_an_option_of_splash_serve(self):
        needs = {
            option.flag: option.needs
            for option in serve_options.SERVE_OPTIONS
            if option.needs is not None
        } | families.LAUNCHER_NEEDS
        with (
            mock.patch("sys.stdout", io.StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            launcher.parse_args(["serve", "--help"])
        flags = set(re.findall(r"(?m)^  (--[a-z-]+)", output.getvalue()))
        self.assertLessEqual(set(needs), flags)

    def test_the_script_prints_the_report(self):
        # As the app runs it: isolated, from its own folder.
        output = subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "install/families.py")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        report = json.loads(output.splitlines()[-1])
        self.assertEqual(
            {name: set(family["unusable"]) for name, family in report.items()},
            UNUSABLE,
        )


if __name__ == "__main__":
    unittest.main()
