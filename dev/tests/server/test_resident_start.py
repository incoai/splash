"""Resident serve-native StartFailed frames before Ready: MEMORY_BUDGET and MODEL."""

import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from server import protocol as wire

ROOT = Path(__file__).resolve().parents[3]
BINARY = ROOT / "build/splash"
MINIMAL_GGUF_HEADER = b"GGUF\x03\x00\x00\x00" + b"\x00" * 16
# Valid GGUF v3 header declaring one 1024-byte F32 tensor whose payload is missing past EOF.
TRUNCATED_TENSOR_GGUF = (
    b"GGUF"
    + struct.pack("<IQQ", 3, 1, 0)
    + struct.pack("<Q", 1)
    + b"x"
    + struct.pack("<IQIQ", 1, 256, 0, 0)
)
VALID_DFLASH2_CONFIG = {
    "architectures": ["DFlash2DraftModel"],
    "hidden_size": 3072,
    "vocab_size": 262144,
    "head_dim": 128,
    "sliding_window": 2048,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "attention_bias": False,
    "tie_word_embeddings": False,
    "num_hidden_layers": 5,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "is_causal": False,
    "layer_types": ["sliding_attention"] * 5,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "dflash_config": {
        "block_size": 8,
        "conv_group_size": 16,
        "conv_kernel_size": 2,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mask_token_id": 500,
        "target_layer_ids": [5, 21, 39, 57, 72],
    },
}
# The minimal non-Q8 GGUF fixture plus 8 GiB explicit experts and external draft needs ~22 GiB of
# Metal working set; require at least 36 GiB physical memory so automatic budget passes on this host.
MIN_PHYSICAL_MEMORY_FOR_LOADER_INTEGRATION = 36 << 30


def _physical_memory_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _has_supported_metal() -> bool:
    result = subprocess.run(
        [str(BINARY), "device-check"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    return result.returncode == 0


def _decode_events(stdout: bytes) -> list:
    events = []
    parser = wire.FrameParser()
    buf = memoryview(stdout)
    while buf:
        step = parser.consume(buf)
        if step.issue is not None:
            raise AssertionError(f"protocol parse issue: {step.issue}")
        if step.frame is not None:
            events.append(wire.decode_frame(step.frame))
        buf = buf[step.consumed_bytes :]
    if issue := parser.finish():
        raise AssertionError(f"truncated native frame at EOF: {issue}")
    return events


def _probe(root: Path, home: Path, args: list[str]):
    result = subprocess.run(
        [str(BINARY), "serve-native", str(root), *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=os.environ | {"HOME": str(home)},
        timeout=30,
    )
    return (
        result.returncode,
        _decode_events(result.stdout),
        result.stderr.decode("utf-8", errors="replace"),
    )


def _make_resident_root(directory: Path) -> Path:
    root = directory / "model"
    (root / "target").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"model_type": "nemochonk"}))
    return root


class ResidentStartFailedTests(unittest.TestCase):
    def test_truncated_or_missing_resident_files_emit_single_model_start_failed(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base / "home"
            home.mkdir()
            root = _make_resident_root(base)
            target = root / "target"

            # Empty target directory (neither params.json nor a GGUF).
            rc, events, _ = _probe(root, home, ["8192", "auto"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertIsInstance(event, wire.StartFailedEvent)
            self.assertIs(event.kind, wire.StartFailureKind.MODEL)
            self.assertEqual(
                (event.required_bytes, event.budget_bytes, event.plan_context_tokens),
                (0, 0, 0),
            )

            # Truncated GGUF header under both auto memory and explicit --expert-memory.
            (target / "model.gguf").write_bytes(b"GGUF\x03\x00\x00\x00")
            for args in (
                ["8192", "auto"],
                ["8192", "auto", "--expert-memory", str(8 << 30)],
                ["8192", str(512 << 20)],
            ):
                with self.subTest(args=args):
                    rc, events, _ = _probe(root, home, args)
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(len(events), 1)
                    event = events[0]
                    self.assertIsInstance(event, wire.StartFailedEvent)
                    self.assertIs(event.kind, wire.StartFailureKind.MODEL)
                    self.assertEqual(
                        (
                            event.required_bytes,
                            event.budget_bytes,
                            event.plan_context_tokens,
                        ),
                        (0, 0, 0),
                    )
                    self.assertIn(b"GGUF", event.message)

            # Truncated params.json in a safetensors resident root.
            (target / "model.gguf").unlink()
            (target / "params.json").write_text('{"dim":')
            rc, events, _ = _probe(root, home, ["8192", "auto"])
            self.assertNotEqual(rc, 0)
            self.assertEqual(len(events), 1)
            self.assertIsInstance(events[0], wire.StartFailedEvent)
            self.assertIs(events[0].kind, wire.StartFailureKind.MODEL)

    def test_tight_memory_caps_emit_memory_budget_start_failed(self):
        if not _has_supported_metal():
            self.skipTest("supported Apple Silicon Metal device required")

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base / "home"
            home.mkdir()
            root = _make_resident_root(base)
            target = root / "target"

            # Tight memory caps on both a valid GGUF header (including explicit --expert-memory)
            # and a safetensors root.
            cases = [
                ("gguf-512m", "model.gguf", MINIMAL_GGUF_HEADER, 512 << 20, []),
                ("gguf-2g", "model.gguf", MINIMAL_GGUF_HEADER, 2 << 30, []),
                (
                    "gguf-512m-off",
                    "model.gguf",
                    MINIMAL_GGUF_HEADER,
                    512 << 20,
                    ["--expert-memory", "off"],
                ),
                (
                    "gguf-512m-8g-experts",
                    "model.gguf",
                    MINIMAL_GGUF_HEADER,
                    512 << 20,
                    ["--expert-memory", str(8 << 30)],
                ),
                ("safetensors-512m", "params.json", b'{"dim": 4096}', 512 << 20, []),
                ("safetensors-2g", "params.json", b'{"dim": 4096}', 2 << 30, []),
            ]
            for label, filename, payload, cap, extra in cases:
                with self.subTest(case=label):
                    for existing in target.iterdir():
                        existing.unlink()
                    (target / filename).write_bytes(payload)
                    rc, events, _ = _probe(root, home, ["8192", str(cap), *extra])
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(len(events), 1)
                    event = events[0]
                    self.assertIsInstance(event, wire.StartFailedEvent)
                    self.assertIs(event.kind, wire.StartFailureKind.MEMORY_BUDGET)
                    self.assertIs(event.bound, wire.ShortfallBound.MAX_MEMORY)
                    self.assertEqual(event.budget_bytes, cap)
                    self.assertGreater(event.required_bytes, cap)
                    self.assertEqual(event.plan_context_tokens, 0)

    def test_loader_errors_emit_model_start_failed_when_budget_fits(self):
        if not _has_supported_metal():
            self.skipTest("supported Apple Silicon Metal device required")
        if _physical_memory_bytes() < MIN_PHYSICAL_MEMORY_FOR_LOADER_INTEGRATION:
            self.skipTest(
                "at least 36 GiB physical memory required for resident auto-budget loader integration"
            )

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base / "home"
            home.mkdir()
            root = _make_resident_root(base)
            target = root / "target"

            # Valid GGUF headers with missing metadata/tensors or truncated tensor payload fail as MODEL
            # immediately without waiting in the startup memory retry window.
            for label, payload, args in (
                ("missing-tensors-auto", MINIMAL_GGUF_HEADER, ["8192", "auto"]),
                (
                    "missing-tensors-streamed",
                    MINIMAL_GGUF_HEADER,
                    ["8192", "auto", "--expert-memory", str(8 << 30)],
                ),
                ("truncated-data-auto", TRUNCATED_TENSOR_GGUF, ["8192", "auto"]),
                (
                    "truncated-data-streamed",
                    TRUNCATED_TENSOR_GGUF,
                    ["8192", "auto", "--expert-memory", str(8 << 30)],
                ),
            ):
                with self.subTest(case=label):
                    for existing in target.iterdir():
                        existing.unlink()
                    (target / "model.gguf").write_bytes(payload)
                    rc, events, _ = _probe(root, home, args)
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(len(events), 1)
                    event = events[0]
                    self.assertIsInstance(event, wire.StartFailedEvent)
                    self.assertIs(event.kind, wire.StartFailureKind.MODEL)

            # Valid external DFlash2 draft config with missing or empty draft safetensors weights
            # must also fail as MODEL during prevalidation before memory admission.
            draft = root / "draft"
            draft.mkdir()
            (draft / "config.json").write_text(json.dumps(VALID_DFLASH2_CONFIG))
            (target / "model.gguf").write_bytes(MINIMAL_GGUF_HEADER)

            for label, draft_weights, expected_fragment in (
                ("draft-missing-weights", None, b"safetensors"),
                (
                    "draft-empty-weights",
                    (2).to_bytes(8, "little") + b"{}",
                    b"layers.0.input_layernorm.weight",
                ),
            ):
                with self.subTest(case=label):
                    weights_path = draft / "model.safetensors"
                    if weights_path.exists():
                        weights_path.unlink()
                    if draft_weights is not None:
                        weights_path.write_bytes(draft_weights)
                    rc, events, _ = _probe(
                        root, home, ["8192", "auto", "--expert-memory", str(8 << 30)]
                    )
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(len(events), 1)
                    event = events[0]
                    self.assertIsInstance(event, wire.StartFailedEvent)
                    self.assertIs(event.kind, wire.StartFailureKind.MODEL)
                    self.assertIn(expected_fragment, event.message)


if __name__ == "__main__":
    unittest.main()
